/**
 * Model-profile editor — the modal owning everything a profile bundles:
 * weights file (via the server file browser), format, family (auto/manual),
 * mmproj (auto/manual, GGUF vision only), the generation defaults
 * (temperature, top-p, top-k, image resolution, max tokens, n_ctx,
 * thinking) and the video
 * frame sampling applied to clips (fps, seconds, frame res). The prompt
 * preset is no longer set here — it is auto-remembered from the last one used
 * in the Caption panel. Delete is a two-step arm; Duplicate reopens the copy
 * as a new profile.
 */

import { useState } from "react";
import {
  useCreateProfile,
  useDeleteProfile,
  useDetectHfRepo,
  useDetectProfileFile,
  useUpdateProfile,
} from "../../api/hooks";
import type { ModelProfile, ProfileFamily } from "../../api/types";
import {
  colors,
  font,
  profileTypeColor,
  radii,
  shadow,
} from "../../design/tokens";
import { Button, Label, Segmented, Slider, Toggle } from "../atoms";
import { ModelFileBrowserModal } from "./ModelFileBrowserModal";

const N_CTX_OPTIONS = [2048, 4096, 8192, 16384, 32768, 65536, 131072];

/** Rough tokens one sampled video frame costs a GGUF vision model. */
const GGUF_TOKENS_PER_FRAME = 256;

type Draft = Omit<ModelProfile, "id">;

const inputStyle = {
  width: "100%",
  padding: "6px 8px",
  borderRadius: radii.control,
  border: `1px solid ${colors.borderControl}`,
  background: colors.input,
  color: colors.text,
  fontSize: 12,
} as const;

function draftFrom(profile: ModelProfile | null): Draft {
  if (profile) {
    const rest = { ...profile } as Partial<ModelProfile>;
    delete rest.id;
    return rest as Draft;
  }
  return {
    name: "",
    source: "local",
    repo: "",
    file: "",
    dir: "",
    format: "gguf",
    type: "",
    type_mode: "auto",
    temp: 0.7,
    top_p: 0.9,
    top_k: 0,
    n_ctx: 8192,
    mmproj_mode: "auto",
    mmproj: null,
    trust_remote_code: false,
    think: "auto",
    max_tok: 512,
    img_res: 1024,
    vid_fps: 2,
    vid_secs: 6,
    vid_res: 448,
    prompt: "",
  };
}

export function ProfileEditorModal({
  profile,
  role,
  families,
  profileCount,
  onClose,
}: {
  /** null = create a new profile. */
  profile: ModelProfile | null;
  role: "caption" | "judge";
  families: ProfileFamily[];
  profileCount: number;
  onClose: () => void;
}) {
  const [isNew, setIsNew] = useState(profile === null);
  const [draft, setDraft] = useState<Draft>(() => draftFrom(profile));
  const [autoName, setAutoName] = useState(profile === null);
  const [armed, setArmed] = useState(false);
  const [browse, setBrowse] = useState<"model" | "mmproj" | null>(null);

  // A clip is sent to a GGUF model as N still frames, each worth roughly
  // GGUF_TOKENS_PER_FRAME tokens: past the profile's context llama.cpp fails
  // the whole media, so the editor says so before the run does.
  const videoFrames = Math.round(draft.vid_fps * draft.vid_secs);
  const contextTight =
    draft.format === "gguf" &&
    videoFrames * GGUF_TOKENS_PER_FRAME + draft.max_tok > draft.n_ctx;

  const create = useCreateProfile();
  const update = useUpdateProfile();
  const remove = useDeleteProfile();
  const detect = useDetectProfileFile();
  const detectHf = useDetectHfRepo();

  const set = (partial: Partial<Draft>) =>
    setDraft((prev) => ({ ...prev, ...partial }));

  const family = families.find((f) => f.key === draft.type);
  const isVisionGguf =
    draft.source === "local" &&
    draft.format === "gguf" &&
    draft.type !== "" &&
    draft.type !== "text";

  const applyDetection = (dir: string, file: string, manualType: boolean) => {
    detect.mutate(
      { dir, file },
      {
        onSuccess: (found) => {
          setDraft((prev) => ({
            ...prev,
            type: manualType ? prev.type : found.type,
            mmproj:
              prev.mmproj_mode === "auto" ? found.mmproj : prev.mmproj,
          }));
        },
      },
    );
  };

  const pickWeights = (dir: string, file: string) => {
    const format = file.toLowerCase().endsWith(".gguf")
      ? ("gguf" as const)
      : ("safetensors" as const);
    const stem = file.replace(/\.[^.]+$/, "");
    setDraft((prev) => ({
      ...prev,
      dir,
      file,
      format,
      // Consent to run a repo's code is given to one model, not to a profile.
      trust_remote_code: false,
      name: autoName || !prev.name ? stem : prev.name,
    }));
    applyDetection(dir, file, draft.type_mode === "manual");
  };

  // Typing a repo id re-guesses format/family/name from the hub (family only
  // while auto; name only while it is still auto or blank).
  const pickRepo = (repo: string) => {
    set({ repo, trust_remote_code: false });
    if (!repo.includes("/")) return;
    detectHf.mutate(repo, {
      onSuccess: (found) => {
        setDraft((prev) => ({
          ...prev,
          format: found.format as "gguf" | "safetensors",
          type: prev.type_mode === "manual" ? prev.type : found.type,
          name:
            autoName || !prev.name.trim() ? found.name || prev.name : prev.name,
        }));
      },
    });
  };

  const switchSource = (source: "local" | "hf") => {
    setDraft((prev) => ({ ...prev, source, trust_remote_code: false }));
    if (source === "hf" && draft.repo.includes("/")) pickRepo(draft.repo);
  };

  const switchFormat = (format: "gguf" | "safetensors") => {
    setDraft((prev) => {
      const keeps = prev.file.toLowerCase().endsWith(`.${format}`);
      return {
        ...prev,
        format,
        file: keeps ? prev.file : "",
        mmproj: keeps ? prev.mmproj : null,
        type: keeps ? prev.type : prev.type_mode === "manual" ? prev.type : "",
      };
    });
  };

  const save = () => {
    if (isNew) {
      create.mutate({ ...draft, role }, { onSuccess: onClose });
    } else if (profile) {
      update.mutate({ id: profile.id, ...draft }, { onSuccess: onClose });
    }
  };

  const canSave =
    !!draft.name.trim() &&
    (draft.source === "hf" ? draft.repo.includes("/") : !!draft.file);
  const detected = detect.data;

  return (
    <div
      onClick={onClose}
      style={{
        position: "fixed",
        inset: 0,
        background: "rgba(10,11,13,0.82)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        zIndex: 500,
      }}
    >
      <div
        onClick={(event) => event.stopPropagation()}
        style={{
          width: 560,
          maxWidth: "94vw",
          maxHeight: "88vh",
          display: "flex",
          flexDirection: "column",
          background: colors.panel,
          border: `1px solid ${colors.borderHover}`,
          borderRadius: radii.modal,
          boxShadow: shadow.modal,
          overflow: "hidden",
        }}
      >
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 8,
            padding: "12px 16px",
            borderBottom: `1px solid ${colors.border}`,
          }}
        >
          <span style={{ fontSize: 14, fontWeight: 700, flex: 1 }}>
            {isNew ? "New model profile" : "Edit model profile"}
          </span>
          <span
            onClick={onClose}
            style={{ cursor: "pointer", color: colors.textMuted }}
          >
            ✕
          </span>
        </div>

        <div style={{ flex: 1, overflowY: "auto", padding: 16 }}>
          <Label>Profile name</Label>
          <input
            value={draft.name}
            onChange={(event) => {
              setAutoName(false);
              set({ name: event.target.value });
            }}
            style={{ ...inputStyle, fontSize: 13, fontWeight: 600 }}
          />

          <div style={{ marginTop: 14 }}>
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                marginBottom: 6,
              }}
            >
              <Label>Model weights</Label>
              <Segmented
                value={draft.source}
                onChange={(value) => switchSource(value as "local" | "hf")}
                options={[
                  { value: "local", label: "Local file" },
                  { value: "hf", label: "Hugging Face" },
                ]}
              />
            </div>
            {draft.source === "local" ? (
              <>
                <div style={{ display: "flex", gap: 8 }}>
                  <input
                    readOnly
                    value={draft.file ? `${draft.dir}\\${draft.file}` : ""}
                    placeholder="No file picked"
                    style={{
                      ...inputStyle,
                      fontFamily: font.mono,
                      fontSize: 11,
                      color: draft.file ? colors.text : colors.textFaint,
                    }}
                  />
                  <Button onClick={() => setBrowse("model")}>Browse…</Button>
                </div>
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    marginTop: 8,
                  }}
                >
                  <span style={{ fontSize: 11, color: colors.textMuted }}>
                    Weights format
                  </span>
                  <Segmented
                    value={draft.format}
                    onChange={(value) =>
                      switchFormat(value as "gguf" | "safetensors")
                    }
                    options={[
                      { value: "gguf", label: "gguf" },
                      { value: "safetensors", label: "safetensors" },
                    ]}
                  />
                </div>
              </>
            ) : (
              <>
                <input
                  value={draft.repo}
                  onChange={(event) => pickRepo(event.target.value)}
                  placeholder="owner/repo — e.g. Qwen/Qwen3.5-9B"
                  style={{ ...inputStyle, fontFamily: font.mono, fontSize: 11 }}
                />
                <div
                  style={{
                    marginTop: 6,
                    fontSize: 10,
                    color: colors.textFaint,
                    lineHeight: 1.4,
                  }}
                >
                  Weights download from the Hugging Face hub into the local
                  cache on first load. Format, model type and vision projector
                  are read from the repo config — no manual setup needed.
                </div>
              </>
            )}
            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: 10,
                marginTop: 8,
              }}
            >
              <span style={{ fontSize: 11, color: colors.textMuted }}>
                Detected:{" "}
                {draft.source === "hf" ? (
                  draft.repo.includes("/") ? (
                    draft.type ? (
                      <TypeBadge type={draft.type} families={families} />
                    ) : (
                      <FromRepoConfigBadge />
                    )
                  ) : (
                    <span style={{ color: colors.textFaint }}>—</span>
                  )
                ) : draft.file ? (
                  <TypeBadge
                    type={
                      draft.type_mode === "auto"
                        ? draft.type
                        : (detected?.type ?? "")
                    }
                    families={families}
                  />
                ) : (
                  <span style={{ color: colors.textFaint }}>—</span>
                )}
              </span>
              <div style={{ flex: 1 }} />
              <span style={{ fontSize: 11, color: colors.textMuted }}>
                Type
              </span>
              <select
                value={draft.type_mode === "auto" ? "auto" : draft.type}
                onChange={(event) => {
                  const value = event.target.value;
                  if (value === "auto") {
                    set({ type_mode: "auto" });
                    if (draft.source === "hf") {
                      if (draft.repo.includes("/")) pickRepo(draft.repo);
                      else set({ type_mode: "auto", type: "" });
                    } else if (draft.file) {
                      applyDetection(draft.dir, draft.file, false);
                    } else {
                      set({ type_mode: "auto", type: "" });
                    }
                  } else {
                    set({ type_mode: "manual", type: value });
                  }
                }}
                style={{ ...inputStyle, width: 220 }}
              >
                <option value="auto">
                  {draft.source === "hf"
                    ? "Auto — detect from repo"
                    : "Auto — detect from filename"}
                </option>
                {families
                  .filter((f) => f.manual)
                  .map((f) => (
                    <option key={f.key} value={f.key}>
                      {f.label}
                    </option>
                  ))}
              </select>
            </div>
          </div>

          {draft.format === "safetensors" && (
            <div
              style={{
                marginTop: 14,
                border: `1px solid ${
                  draft.trust_remote_code ? colors.warnBorder : colors.border
                }`,
                background: draft.trust_remote_code
                  ? colors.warnBg
                  : colors.toolbar,
                borderRadius: radii.card,
                padding: "10px 12px",
              }}
            >
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                }}
              >
                <Label>Run the repository's code</Label>
                <Toggle
                  checked={draft.trust_remote_code === true}
                  onChange={(value) => set({ trust_remote_code: value })}
                />
              </div>
              <div
                style={{
                  marginTop: 6,
                  fontSize: 10,
                  color: draft.trust_remote_code
                    ? colors.warn
                    : colors.textFaint,
                  lineHeight: 1.4,
                }}
              >
                {draft.trust_remote_code
                  ? "Python files from this model's repository will run on " +
                    "your machine with your access rights. Keep this on " +
                    "only if you trust its author."
                  : "Off is right for almost every model. A few ship their " +
                    "own Python code and refuse to load without it."}
              </div>
            </div>
          )}

          {isVisionGguf && (
            <div
              style={{
                marginTop: 14,
                border: `1px solid ${colors.border}`,
                background: colors.toolbar,
                borderRadius: radii.card,
                padding: "10px 12px",
              }}
            >
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  marginBottom: 8,
                }}
              >
                <Label>MMPROJ — vision projector</Label>
                <Segmented
                  value={draft.mmproj_mode}
                  onChange={(value) => {
                    if (value === "manual") {
                      set({ mmproj_mode: "manual" });
                      setBrowse("mmproj");
                    } else {
                      set({ mmproj_mode: "auto" });
                      if (draft.file) {
                        applyDetection(draft.dir, draft.file, true);
                      }
                    }
                  }}
                  options={[
                    { value: "auto", label: "Auto-detect" },
                    { value: "manual", label: "Manual" },
                  ]}
                />
              </div>
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 8,
                  fontFamily: font.mono,
                  fontSize: 10.5,
                }}
              >
                <span
                  style={{
                    flex: 1,
                    color: draft.mmproj ? colors.ok : colors.danger,
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                    whiteSpace: "nowrap",
                  }}
                >
                  {draft.mmproj
                    ? `✓ ${draft.mmproj}`
                    : "✕ none found next to the model"}
                </span>
                <span
                  onClick={() => setBrowse("mmproj")}
                  style={{ color: colors.accent, cursor: "pointer" }}
                >
                  change
                </span>
              </div>
            </div>
          )}

          <div
            style={{
              marginTop: 16,
              paddingTop: 14,
              borderTop: `1px solid ${colors.border}`,
              display: "flex",
              flexDirection: "column",
              gap: 12,
            }}
          >
            <Label>Generation defaults</Label>
            <FieldRow label={`Temperature · ${draft.temp.toFixed(2)}`}>
              <Slider
                min={0}
                max={2}
                step={0.05}
                value={draft.temp}
                onChange={(temp) => set({ temp })}
              />
            </FieldRow>
            <FieldRow label={`Top-p · ${draft.top_p.toFixed(2)}`}>
              <Slider
                min={0}
                max={1}
                step={0.05}
                value={draft.top_p}
                onChange={(top_p) => set({ top_p })}
              />
            </FieldRow>
            <FieldRow
              label={`Top-k · ${draft.top_k === 0 ? "off" : draft.top_k}`}
            >
              <Slider
                min={0}
                max={200}
                step={5}
                value={draft.top_k}
                onChange={(top_k) => set({ top_k })}
              />
            </FieldRow>
            <FieldRow label={`Image res. · ${draft.img_res}px`}>
              <Slider
                min={512}
                max={2048}
                step={128}
                value={draft.img_res}
                onChange={(img_res) => set({ img_res })}
              />
            </FieldRow>
            <FieldRow label="Max new tokens">
              <input
                value={String(draft.max_tok)}
                onChange={(event) =>
                  set({ max_tok: Number(event.target.value) || 0 })
                }
                style={{ ...inputStyle, width: 100, fontFamily: font.mono }}
              />
            </FieldRow>
            {draft.format === "gguf" && (
              <FieldRow label="Context (n_ctx)">
                <select
                  value={draft.n_ctx}
                  onChange={(event) =>
                    set({ n_ctx: Number(event.target.value) })
                  }
                  style={{ ...inputStyle, width: 130 }}
                >
                  {N_CTX_OPTIONS.map((n) => (
                    <option key={n} value={n}>
                      {n}
                    </option>
                  ))}
                </select>
              </FieldRow>
            )}
            {family?.think && (
              <FieldRow label="Thinking">
                <Segmented
                  value={draft.think}
                  onChange={(think) => set({ think })}
                  options={[
                    { value: "off", label: "Off" },
                    { value: "auto", label: "Auto" },
                    { value: "show", label: "On" },
                  ]}
                />
              </FieldRow>
            )}
          </div>

          <div
            style={{
              marginTop: 16,
              paddingTop: 12,
              borderTop: `1px solid ${colors.border}`,
              display: "flex",
              flexDirection: "column",
              gap: 9,
            }}
          >
            <div style={{ display: "flex", alignItems: "baseline", gap: 8 }}>
              <Label>Video sampling</Label>
              <span style={{ fontSize: 9.5, color: colors.textFaint }}>
                frames sent to the VLM for video clips
              </span>
            </div>
            <FieldRow label={`Sample fps · ${draft.vid_fps}`}>
              <Slider
                min={0.5}
                max={25}
                step={0.5}
                value={draft.vid_fps}
                onChange={(vid_fps) => set({ vid_fps })}
              />
            </FieldRow>
            <FieldRow label="Seconds sampled">
              <div
                style={{ display: "flex", alignItems: "center", gap: 8 }}
              >
                <input
                  value={String(draft.vid_secs)}
                  onChange={(event) =>
                    set({ vid_secs: Number(event.target.value) || 0 })
                  }
                  style={{ ...inputStyle, width: 80, fontFamily: font.mono }}
                />
                <span style={{ fontSize: 10, color: colors.textFaint }}>
                  longer clips: frames spread evenly
                </span>
              </div>
            </FieldRow>
            <FieldRow label={`Frame res. · ${draft.vid_res}px`}>
              <Slider
                min={256}
                max={1024}
                step={64}
                value={draft.vid_res}
                onChange={(vid_res) => set({ vid_res })}
              />
            </FieldRow>
            <div
              style={{
                fontSize: 10,
                fontFamily: font.mono,
                color: colors.textFaint,
              }}
            >
              {`≈ ${videoFrames} frames per clip · each sent at ` +
                `${draft.vid_res}px`}
            </div>
            {contextTight && (
              <div
                style={{ fontSize: 10, color: colors.warn, lineHeight: 1.5 }}
              >
                {`${videoFrames} frames need roughly ` +
                  `${videoFrames * GGUF_TOKENS_PER_FRAME} tokens — more than ` +
                  `this profile's ${draft.n_ctx}-token context leaves for ` +
                  `${draft.max_tok} new tokens. A clip will fail to caption: ` +
                  "sample fewer seconds, drop the fps, or raise Context " +
                  "(n_ctx)."}
              </div>
            )}
          </div>
        </div>

        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 8,
            padding: "12px 16px",
            borderTop: `1px solid ${colors.border}`,
          }}
        >
          {!isNew && profileCount > 1 && profile && (
            <Button
              variant="danger"
              onClick={() => {
                if (!armed) {
                  setArmed(true);
                  return;
                }
                remove.mutate(profile.id, { onSuccess: onClose });
              }}
            >
              {armed ? "Really delete?" : "Delete"}
            </Button>
          )}
          {!isNew && (
            <Button
              onClick={() => {
                setIsNew(true);
                setArmed(false);
                set({ name: `${draft.name} (copy)` });
              }}
            >
              Duplicate
            </Button>
          )}
          <div style={{ flex: 1 }} />
          <Button variant="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button
            variant="accent"
            disabled={!canSave || create.isPending || update.isPending}
            onClick={save}
          >
            Save profile
          </Button>
        </div>
      </div>

      {browse && (
        <ModelFileBrowserModal
          target={browse}
          format={draft.format}
          initialPath={draft.dir}
          onClose={() => setBrowse(null)}
          onPick={(dir, file) => {
            if (browse === "model") pickWeights(dir, file);
            else set({ mmproj: file, mmproj_mode: "manual" });
          }}
        />
      )}
    </div>
  );
}

export function TypeBadge({
  type,
  families,
}: {
  type: string;
  families: ProfileFamily[];
}) {
  if (!type) {
    return (
      <span
        style={{
          fontFamily: font.mono,
          fontSize: 8.5,
          fontWeight: 700,
          color: colors.warn,
        }}
      >
        not recognized
      </span>
    );
  }
  const label = families.find((f) => f.key === type)?.label ?? type;
  return (
    <span
      title={label}
      style={{
        fontFamily: font.mono,
        fontSize: 8.5,
        fontWeight: 700,
        padding: "1px 5px",
        borderRadius: 4,
        background: colors.card,
        color: profileTypeColor(type),
      }}
    >
      {type}
    </span>
  );
}

/** Amber badge when an HF profile's family is left to the repo config. */
function FromRepoConfigBadge() {
  return (
    <span
      title="Resolved from the repo config at load"
      style={{
        fontFamily: font.mono,
        fontSize: 8.5,
        fontWeight: 700,
        color: colors.warn,
      }}
    >
      from repo config
    </span>
  );
}

function FieldRow({
  label,
  children,
}: {
  label: string;
  children: React.ReactNode;
}) {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
      <span
        style={{
          width: 170,
          flex: "none",
          fontSize: 11.5,
          color: colors.textSecondary,
        }}
      >
        {label}
      </span>
      <div style={{ flex: 1 }}>{children}</div>
    </div>
  );
}
