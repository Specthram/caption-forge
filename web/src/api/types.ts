/** Shared API payload types (mirrors the FastAPI JSON shapes). */

export type ViewId =
  | "caption"
  | "datasets"
  | "media"
  | "tags"
  | "libraries"
  | "deploy"
  | "settings"
  | "system";

export interface ModelInfo {
  name: string;
  type: string;
  format: string;
  hf_config: string | null;
  has_mmproj: boolean;
}

/** One model profile: weights + everything needed to load and run them. */
export interface ModelProfile {
  id: number;
  name: string;
  /** Where the weights come from: a local file, or a Hugging Face repo. */
  source: "local" | "hf";
  /** HF hub repo id (source === "hf"), e.g. "Qwen/Qwen3-VL-8B-Instruct". */
  repo: string;
  file: string;
  dir: string;
  format: "gguf" | "safetensors";
  /** Family key ("" = unrecognized safetensors). */
  type: string;
  type_mode: "auto" | "manual";
  temp: number;
  /** Nucleus sampling: share of the probability mass kept (0–1). */
  top_p: number;
  /** Top-k candidates kept per step (0 = no top-k filtering). */
  top_k: number;
  n_ctx: number;
  mmproj_mode: "auto" | "manual";
  mmproj: string | null;
  /** Safetensors only: may run the Python files shipped with its repo. */
  trust_remote_code?: boolean;
  think: string;
  max_tok: number;
  img_res: number;
  /** Video frame sampling: fps sampled from the clip (0.5–8). */
  vid_fps: number;
  /** Seconds of the clip sampled (frames spread evenly over a longer one). */
  vid_secs: number;
  /** Longest side (px) each sampled frame is resized to (256–1024). */
  vid_res: number;
  /** Prompt preset title last used with the profile (auto-remembered). */
  prompt: string;
  /** HF repo already in the local hub cache (always true for local). */
  cached?: boolean;
}

/** Family/format/name guessed from a Hugging Face repo id. */
export interface HfRepoDetect {
  type: string;
  format: string;
  name: string;
}

export interface ProfileFamily {
  key: string;
  label: string;
  think: boolean;
  /** Offered in the editor's manual type list. */
  manual: boolean;
}

export interface ProfilesResponse {
  profiles: ModelProfile[];
  active_id: number;
  judge_id: number;
  loaded_id: number | null;
  families: ProfileFamily[];
}

/** Type/mmproj auto-detection result for a picked weights file. */
export interface ProfileDetect {
  type: string;
  format: string | null;
  mmproj: string | null;
  name: string;
}

/** Live memory of the primary CUDA GPU (all figures in GB). */
export interface GpuInfo {
  name: string;
  total_gb: number;
  used_gb: number;
  free_gb: number;
}

export interface ModelStatus {
  loaded: boolean;
  name: string | null;
  type: string | null;
  format: string | null;
  status: string;
  vram_total_gb: number | null;
  gpu: GpuInfo | null;
  device: string;
}

/**
 * One preset, two prompts: ``prompt`` is applied to photos and
 * ``video_prompt`` to video clips and virtual aliases, routed by media type
 * at generation time.
 */
export interface PromptPreset {
  title: string;
  prompt: string;
  video_prompt: string;
  builtin: boolean;
}

export interface PromptsResponse {
  prompts: PromptPreset[];
  selected: string | null;
  temperature: number;
  think_mode: string;
}

export interface DatasetInfo {
  id: number;
  name: string;
  count: number;
  deploy_name: string;
  deploy_resolution: number;
  /** Route silent videos to a `_NOAUDIO` sibling folder at deploy time. */
  deploy_split_audio: boolean;
}

/** Photo / clip split of a dataset (the prompt tab badges). */
export interface DatasetMediaCounts {
  images: number;
  videos: number;
}

/** A crop rectangle, in percentages of the source image. */
export interface CropRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export type CropRatio =
  | "free"
  | "1:1"
  | "3:2"
  | "2:3"
  | "4:3"
  | "3:4"
  | "16:9"
  | "9:16";

/**
 * What a card or a detail carries when it *is* a crop: the image it frames,
 * the rectangle and the size it renders to. `null` on an ordinary media.
 */
export interface CropInfo {
  parent_media_id: number;
  rect: CropRect;
  ratio: CropRatio;
  width: number;
  height: number;
}

/** One crop of a media, as listed in the detail panels. */
export interface Crop {
  id: number;
  parent_media_id: number;
  rect: CropRect;
  ratio: CropRatio;
  width: number;
  height: number;
  thumb: string;
  dataset_ids: number[];
  /** Whether the crop already stands in the dataset being looked at. */
  in_dataset: boolean;
}

/** The source image the overlay frames (dimensions probed when unindexed). */
export interface CropSource {
  media_id: number;
  name: string;
  width: number;
  height: number;
  file: string;
}

/** A video alias's in/out points, in seconds of the source. */
export interface ClipRange {
  start: number;
  end: number;
}

/** The training profile a video's segments are cut against. */
export type ClipMode = "wan" | "ltx" | "custom";

/**
 * What a card or a detail carries when it *is* a video alias: the video it
 * segments, the in/out points, the rectangle and the target frame rate.
 * `null` on anything that is not a clip.
 */
export interface ClipInfo {
  parent_media_id: number;
  range: ClipRange;
  rect: CropRect;
  ratio: CropRatio;
  fps: number;
  mute: boolean;
  frames: number;
  duration: number;
  width: number;
  height: number;
}

/** One video alias of a source video, as listed in the detail panels. */
export interface VideoClip extends ClipInfo {
  id: number;
  deploy_width: number;
  deploy_height: number;
  thumb: string;
  dataset_ids: number[];
  /** Whether the clip already stands in the dataset being looked at. */
  in_dataset: boolean;
}

/** A profile's frame rule and deploy resolution (mirrors src.clips). */
export interface ClipProfile {
  fps: number;
  /** The frame rule: valid counts are `mod * n + base`. */
  mod: number;
  base: number;
  short_side: number;
  frames: number;
}

/** A video's own target-fps configuration, resolved against its profile. */
export interface VideoConfig {
  media_id: number;
  mode: ClipMode;
  fps: number;
  mod: number;
  base: number;
  short_side: number;
  frames: number;
}

/** What a dataset's videos agree on, for the bulk target-fps bar. */
export interface DatasetVideoConfig {
  /** Source videos the bulk control writes to; 0 hides the bar. */
  videos: number;
  /** The shared profile key, or "mixed" when they diverge. */
  mode: ClipMode | "mixed";
  /** The shared target fps, or null when they diverge. */
  fps: number | null;
  /** The shared frame rule (`mod * n + base`), or null when they diverge. */
  mod: number | null;
  base: number | null;
}

/**
 * The source video the editor opens on. The timing is probed live (the index
 * stores none of it) and `ffmpeg` says whether a segment could be deployed at
 * all — without it the editor refuses to open.
 */
export interface ClipSource {
  media_id: number;
  name: string;
  width: number;
  height: number;
  duration: number;
  fps: number;
  has_audio: boolean;
  file: string;
  config: VideoConfig;
  profiles: Record<ClipMode, ClipProfile>;
  /** Clean integer decimations of the source rate, offered as chips. */
  decimations: { fps: number; divisor: number }[];
  resample: "exact" | "resample" | "upsample";
  ffmpeg: boolean;
}

export interface CaptionCard {
  key: string;
  name: string;
  is_video: boolean;
  /** The source video's length in seconds — see `MediaGridCard.duration`. */
  duration: number | null;
  /** The video's native frame rate, shown in the duration tooltip. */
  source_fps: number | null;
  missing: boolean;
  hidden: boolean;
  repeats: number;
  thumb: string;
  quality: number | null;
  caption: string;
  review: string;
  review_issues: string[];
  grounding: GroundingSummary | null;
  ext: string;
  revisions: number;
  revision_pinned: boolean;
  crop: CropInfo | null;
  clip: ClipInfo | null;
}

/**
 * The grounding tiles of a card: how many claims SigLIP supports, against
 * the configured threshold. `coverage` is the share of the *caption* those
 * validated claims account for — image-area coverage needs the heat maps,
 * which only the modal computes. `stale` means the scores were produced by
 * a different checkpoint and are not comparable to the current one's.
 */
export interface GroundingSummary {
  validated: number;
  flagged: number;
  total: number;
  coverage: number;
  stale: boolean;
}

export interface CaptionGrid {
  total: number;
  items: CaptionCard[];
}

/**
 * One family of the Balance tree (saved with the dataset).
 *
 * `mode` combines the family's own words — which are tag names: `any` counts
 * a media carrying one of them, `all` only one carrying every one (a
 * conjunction — "portrait *and* outdoor"). `target` is a percentage of
 * **exposure** inside the parent (inside the dataset, for a root), or null
 * for no target. A child `inherit`s by default: it counts inside its parent
 * and reuses its modes and excludes; detached, it matches the whole dataset.
 */
export interface BalanceNode {
  id: string;
  label: string;
  words: string[];
  mode: "any" | "all";
  /** Words that throw a media back out of the family. */
  neg: string[];
  /** `any` excludes on the first negative that matches, `all` on every one. */
  neg_mode: "any" | "all";
  /** False detaches the family from its parent (roots ignore it). */
  inherit: boolean;
  target: number | null;
  children: BalanceNode[];
}

/** One measured family: the tree flattened depth-first, with its counts. */
export interface BalanceRow {
  id: string;
  label: string;
  depth: number;
  sibling_index: number;
  parent_id: string | null;
  /** Null on a root — and on a detached family, which reads "of dataset". */
  parent_label: string | null;
  /** Ancestors then self, for the breadcrumb title. */
  path: string[];
  count: number;
  /** The family's own words, for the FIND picker. */
  words: string[];
  /** What training sees of the family: its media's repeats, summed. */
  exposure: number;
  /** The same sum over the family's pool (its parent, or the dataset). */
  parent_exposure: number;
  target: number | null;
  /** Exposure share minus target, in points; null without a target. */
  deviation: number | null;
  within_tolerance: boolean;
  /** Whether the family was cut loose from its parent's pool. */
  detached: boolean;
  /** Sub-family exposures as a % of this family, only when they exceed it. */
  children_sum: number | null;
}

/** One media the solver leans on hardest (the "most repeated" panel). */
export interface BalanceRepeated {
  key: string;
  name: string;
  is_video: boolean;
  thumb: string;
  repeats: number;
  /** The dataset is thin here — the cure is more images, not more copies. */
  hot: boolean;
  families: { node_id: string; label: string }[];
  /** Every word of its families, for the FIND picker. */
  words: string[];
}

/** The solver knobs, stored on the dataset. */
export interface BalanceSettings {
  /** How many points of exposure a family may sit from its target. */
  tolerance: number;
  /** The ceiling on one media's repeat count. */
  max_repeats: number;
}

export interface BalanceDistribution extends BalanceSettings {
  total: number;
  /** How many media the dataset hides — excluded unless asked for. */
  hidden: number;
  /** Media no root family matched. */
  no_match: number;
  /** How many times a media landed in more than one sibling family. */
  overlaps: number;
  /** The train set after repeats: every media's count, summed. */
  exposure: number;
  /** Media the solver dropped out of the train set (×0). */
  excluded: number;
  /** Targeted families further from their target than the tolerance. */
  out_of_tolerance: number;
  most_repeated: BalanceRepeated[];
  tree: BalanceNode[];
  nodes: BalanceRow[];
}

/** The machine-wide deploy settings: the root every target hangs under. */
export interface DeploySettings {
  /** The folder every dataset resolves its target under; empty disables. */
  root: string;
}

/** How a dataset's repeat counts hit the disk. */
export type DeployLayout = "folders" | "copies";

/** Two datasets resolving to the very same folder — nobody may write. */
export interface DeployCollision {
  /** The `parent/leaf` both datasets resolve to. */
  path: string;
  /** Every dataset in the clash, by name. */
  datasets: string[];
}

/**
 * One dataset's tile in the Deploy workspace.
 *
 * `status` is derived by diffing the database against the folders — `green`
 * synced, `orange` out of date, `red` never synced, `none` no deploy root.
 */
export interface DeployState {
  id: number;
  name: string;
  /** Whether the dataset is on the deploy list at all. */
  deployed: boolean;
  /** The raw target path as typed; empty means "the dataset name". */
  target: string;
  layout: DeployLayout;
  /** The resolved folder pattern, `{repeats}` standing for the counts. */
  path: string;
  status: "green" | "orange" | "red" | "none" | "white";
  counts: { synced: number; stale: number; missing: number; hidden: number };
  /** Files a sync would write, repeats included. */
  files: number;
  media: number;
  resolution: number;
  caption_type: string;
  split: boolean;
  trigger: string;
  size_bytes: number;
  last_run: DeployRun | null;
  collision: DeployCollision | null;
}

export interface DeployRun {
  summary: string;
  status: "done" | "warn";
  at: string;
}

/**
 * The Deploy workspace's frame, before any folder has been diffed.
 *
 * Cheap to read, so the view can draw its tiles at once and fill each one in
 * from its own `DeployState` as the scan progresses. Datasets that are *not*
 * on the list ride along for the "add a dataset" picker.
 */
export interface DeployFleet extends DeploySettings {
  datasets: {
    id: number;
    name: string;
    deployed: boolean;
    media: number;
    uncaptioned: number;
  }[];
  collisions: { path: string; datasets: { id: number; name: string }[] }[];
}

/** A folder under the root that no listed dataset writes into. */
export interface DeployOrphans {
  root: string;
  folders: { path: string; name: string; files: number; bytes: number }[];
}

/** What taking the deployed sidecars back did, counted in media. */
export interface DeployFromDestination {
  /** Captions saved as a new latest version. */
  updated: number;
  /** Sidecars that already say what the database does. */
  unchanged: number;
  /** Media with no sidecar on disk (never synced, or deleted). */
  missing: number;
  /** Sidecars blanked by hand — left alone, a caption is never wiped. */
  empty: number;
  /** What a sync would still do once the captions are taken back. */
  remaining: { missing: number; stale: number; pruned: number };
}

/** Why a media is not written out (see `src.deploy.skip_reason`). */
export type DeploySkip =
  | "hidden"
  | "missing"
  | "no_caption"
  | "excluded"
  | "fps";

/** One dataset's deploy panel: what is set, what a write would do. */
export interface DeployTarget {
  target: {
    /** Path relative to the root; the last segment names the folder. */
    target: string;
    layout: DeployLayout;
    resolution: number;
    caption_type: string;
    split: boolean;
    prune: boolean;
    deployed: boolean;
  };
  /** The deploy root, forward-slashed, so the panel can print full paths. */
  root: string;
  /** The resolved parent and folder name of the stored target. */
  parent: string;
  leaf: string;
  /** Whether the stored target held `..` or an absolute path. */
  rejected: boolean;
  path: string;
  /** The dataset's trigger words as one comma-separated line. */
  trigger: string;
  status: DeployState["status"];
  collision: DeployCollision | null;
  /** The differential plan, computed live and never written down. */
  plan: {
    missing: number;
    stale: number;
    synced: number;
    pruned: number;
    files: number;
  };
  /** How many media carry each repeat count — the layout preview. */
  groups: { repeats: number; media: number }[];
  excluded: {
    reason: DeploySkip;
    media: { key: string; name: string; thumb: string }[];
  }[];
  runs: DeployRun[];
}

export interface BalanceCard {
  key: string;
  name: string;
  is_video: boolean;
  duration: number | null;
  missing: boolean;
  hidden: boolean;
  thumb: string;
  quality: number | null;
  /** The families the media landed in, deepest first (at most three). */
  groups: { node_id: string; label: string }[];
  /** How many copies a deploy writes — 0 when the solver excluded it. */
  repeats: number;
  crop: CropInfo | null;
  clip: ClipInfo | null;
}

export interface BalanceGrid {
  total: number;
  items: BalanceCard[];
  /** The selected bucket no longer exists (edits dissolved it). */
  stale: boolean;
}

export interface TagChipData {
  id: number;
  name: string;
  category: string;
  color: string;
  /** Added by a library's bulk tags: read-only outside Libraries. */
  locked: boolean;
}

/** A tag a library added to / removed from all its media. */
export interface LibraryTagRule {
  id: number;
  name: string;
  color: string;
  mode: "add" | "remove";
}

/**
 * One row of the versions overlay's media list: how deep the media's
 * history is and what this dataset currently shows of it. `state` drives the
 * row's dot — "none" (nothing captioned yet), "follow", "pinned" or "branch"
 * (frozen on a sub-tree node).
 */
export interface VersionRow {
  key: string;
  versions: number;
  state: "none" | "follow" | "pinned" | "branch";
  pinned: boolean;
  head_label: string;
  effective_label: string;
  /** The shown version has a parent — "roll back one version" can run. */
  can_rollback: boolean;
  /** How many of its revisions no head and no dataset points at. */
  prunable: number;
}

/** A dataset freezing one revision, shown as a pin chip on its card. */
export interface VersionPin {
  id: number;
  name: string;
}

/**
 * One node of a media's version tree. `label` numbers the trunk (r1, r2, ...)
 * and names sub-trees after their parent (r2·a); `parent_label` is null
 * when the parent was pruned away.
 */
export interface VersionNode {
  id: number;
  label: string;
  depth: number;
  parent_label: string | null;
  alias: string;
  source: string;
  message: string;
  created_at: string;
  text: string;
  is_head: boolean;
  is_effective: boolean;
  pins: VersionPin[];
  prunable: boolean;
  scores: Record<string, number | null>;
}

/** One media's whole version tree, newest node first. */
export interface VersionTree {
  key: string;
  versions: number;
  head_id: number | null;
  head_text: string;
  effective_id: number | null;
  effective_label: string;
  pinned: boolean;
  nodes: VersionNode[];
}

export interface RevisionOption {
  label: string;
  value: number | string;
}

/** One folder listing from the server-side directory browser. */
export interface FolderListing {
  path: string;
  /** Where "up" goes: "" back to drive roots, null when already at the top. */
  parent: string | null;
  is_root: boolean;
  entries: { name: string; path: string }[];
}

export interface FileListing {
  path: string;
  parent: string | null;
  is_root: boolean;
  entries: { name: string; path: string; kind: "dir" | "file"; size?: number }[];
}

export interface MediaMeta {
  width: number | null;
  height: number | null;
  size_bytes: number;
  sha256: string;
  datasets: number;
}

export interface MediaDetail {
  key: string;
  name: string;
  is_video: boolean;
  missing: boolean;
  favorite: boolean;
  hidden: boolean;
  repeats: number;
  file: string;
  thumb: string;
  caption: string;
  char_count: number;
  word_count: number;
  revisions: RevisionOption[];
  revision_value: number | string | null;
  tags: TagChipData[];
  /** Tags a library removed: they cannot be added to this media. */
  blocked_tag_ids: number[];
  meta: MediaMeta;
  quality: number | null;
  quality_metric: string | null;
  quality_scores: Record<string, number | null>;
  review: string;
  review_issues: string[];
  grounding: GroundingSummary | null;
  caption_score: CaptionScoreLine[];
  deploy: string;
  /** Set when the focused media is itself a virtual crop. */
  crop: CropInfo | null;
  /** Set when the focused media is itself a virtual video alias. */
  clip: ClipInfo | null;
}

/**
 * One line of the reference-free caption-score card: an encoder family, the
 * checkpoint in effect and the 0-100 score it gave the whole caption (null
 * when never run). `stale` marks a score left by a checkpoint that is no
 * longer the configured one, so its number is not comparable to the others.
 */
export interface CaptionScoreLine {
  kind: string;
  label: string;
  model_id: string;
  score: number | null;
  stale: boolean;
}

/** One encoder column of the dataset caption-score report. */
export interface CaptionScoreReportKind {
  kind: string;
  label: string;
  model_id: string;
}

/** One media row of the dataset caption-score report. */
export interface CaptionScoreReportMedia {
  key: string;
  name: string;
  scores: Record<string, number>;
  stale: Record<string, boolean>;
  /** Mean across the encoders that scored it — the ranking key. */
  mean: number;
}

/**
 * The Datasets → Caption score report: every media's reference-free scores
 * aggregated. `media` is sorted worst-first so the captions dragging the
 * dataset average down sit at the top.
 */
export interface CaptionScoreReport {
  kinds: CaptionScoreReportKind[];
  averages: Record<string, number | null>;
  overall: number | null;
  scored_media: number;
  total_media: number;
  media: CaptionScoreReportMedia[];
}

export interface TagCategory {
  id: number;
  name: string;
  color: string;
  count?: number;
}

export interface TagItem {
  id: number;
  name: string;
  usage_count: number;
}

export interface TagListPage {
  total: number;
  items: TagItem[];
}

export interface MediaGridCard {
  key: string;
  name: string;
  thumb: string;
  quality: number | null;
  width: number | null;
  height: number | null;
  favorite: boolean;
  /** Hidden inside the dataset: greyed in the grid, skipped by deploy. */
  hidden?: boolean;
  is_video: boolean;
  /**
   * A source video's length in seconds, probed by the Index chain. Null on an
   * image and on a video never indexed — the ▶ badge then stays off and the
   * card sorts last in both duration directions.
   */
  duration: number | null;
  /** The video's native frame rate, shown in the duration tooltip. */
  source_fps: number | null;
  /** Non-null when the card is a virtual crop of another media. */
  crop?: CropInfo | null;
  /** Non-null when the card is a virtual video alias of another media. */
  clip?: ClipInfo | null;
  /** Aggregate watermark status, when the media carries zones or is excluded. */
  wm_status?: WatermarkStatus | null;
}

export interface MediaGridPage {
  total: number;
  items: MediaGridCard[];
}

/** The sidebar badges (the Caption one is derived from the active dataset). */
export interface NavCounts {
  media: number;
  tags: number;
  libraries: number;
}

/** Why a candidate is flagged as a near-duplicate of the set. */
export interface NearDup {
  media_id: number;
  name: string;
  /** Perceptual-hash similarity, 0-100. */
  similarity: number;
  /** DINOv2 cosine, 0-1. */
  cosine: number;
  /** "hash" = probable duplicate, "cosine" = close neighbour. */
  kind: "hash" | "cosine";
}

/** A library media ranked against the dataset being composed. */
export interface ComposeCandidate extends MediaGridCard {
  /** Normalized 0-100 quality for the selected metric, null when unscored. */
  score: number | null;
  /** How much visual ground the media adds to the set, 0-1. */
  gain: number;
  near_dup: NearDup | null;
  in_gap: boolean;
  /** Already linked to the dataset: the card is ticked and locked. */
  in_dataset: boolean;
  /** Map point in the coverage viewBox, null when never embedded. */
  xy: [number, number] | null;
  metric: string;
}

export interface ComposeCandidatesPage {
  /** How many rows the grid pages through — candidates *and* members. */
  total: number;
  /** How many of those rows are media the dataset already holds. */
  members: number;
  /** How many candidates exist before any filter. */
  pool: number;
  /**
   * Every filtered candidate id — "Select all". Empty unless the request
   * asked for it (``want_ids``): at library scale the list dwarfs the
   * rest of the payload.
   */
  ids: number[];
  items: ComposeCandidate[];
  /**
   * A sampled map cloud of the filtered set, not just the page, and not
   * one point per candidate: the map draws a density, and the server
   * strides it down before the browser has to lay it out.
   */
  pool_points: [number, number][];
  gap_count: number;
  semantic_available: boolean;
  metrics: { id: string; label: string }[];
  libraries: string[];
}

export interface ComposeZone {
  x: number;
  y: number;
  r: number;
}

export interface ComposeFramingRow {
  bucket: string;
  base: number;
  added: number;
  total: number;
  share: number;
  under: boolean;
}

export interface ComposePreview {
  score: number | null;
  base_score: number | null;
  delta: number | null;
  grade: string;
  pillars: {
    quality: number | null;
    diversity: number | null;
    hygiene: number;
    duplicates: number;
  };
  size: {
    base: number;
    picked: number;
    total: number;
    min: number;
    max: number;
    percent: number;
    over: boolean;
  };
  framing: ComposeFramingRow[];
  dup_alerts: { media_id: number; name: string; near_dup: NearDup }[];
  map: {
    dataset: [number, number][];
    selected: [number, number][];
    zones: ComposeZone[];
    width: number;
    height: number;
  };
  advice: { tone: "ok" | "warn" | "danger" | "info"; text: string }[];
}

export interface Triggerword {
  id: number;
  name: string;
}

export interface LibraryCard extends MediaGridCard {
  tags: { name: string; color: string }[];
  tag_count: number;
}

export interface LibraryGridPage {
  total: number;
  items: LibraryCard[];
}

export interface MediaFullDetail {
  key: string;
  name: string;
  is_video: boolean;
  favorite: boolean;
  /** Set when the focused media is itself a virtual crop. */
  crop: CropInfo | null;
  /** Set when the focused media is itself a virtual video alias. */
  clip: ClipInfo | null;
  file: string;
  thumb: string;
  meta: {
    width: number | null;
    height: number | null;
    sha256: string;
    files: number;
    effective: string | null;
  };
  quality_scores: Record<string, number | null>;
  datasets: string[];
  tags: {
    category: string;
    color: string;
    tags: { id: number; name: string; locked: boolean }[];
  }[];
  /** Tags a library removed: they cannot be added to this media. */
  blocked_tag_ids: number[];
  /** Reference-free "Tags Score" lines (tags scored as one joined text). */
  tag_score: CaptionScoreLine[];
  captions: { type: string; preview: string }[];
}

export interface TaggerModel {
  source: string;
  label: string;
  available: boolean;
}

export interface TaggerModels {
  models: TaggerModel[];
  default_source: string;
  general: number;
  character: number;
}

export interface LibrarySource {
  id: number;
  name: string;
  path: string;
  recursive: boolean;
  internal: boolean;
  count: number;
  /** Set on a sub-library: the parent folder library it was promoted from. */
  parent_library_id: number | null;
  /** A sub-library's folder path relative to its parent root (null on top). */
  rel_path: string | null;
  /** Whether the library carries a subfolder mapping (renders a group card). */
  mapped: boolean;
  /** How many folder rules the mapping stores. */
  rule_count: number;
  /** How many mapped folders are skipped (excluded). */
  skipped_folders: number;
  /** How many sub-libraries the library owns. */
  sub_count: number;
}

/** One sub-folder node of the mapping wizard's tree (see /folder-tree). */
export interface FolderTreeNode {
  rel_path: string;
  name: string;
  /** Media sitting directly in this folder. */
  own: number;
  /** Media in this folder and every descendant. */
  total: number;
  /** Up to three sample media file paths (unused by the placeholder minis). */
  samples: string[];
  children: FolderTreeNode[];
}

export interface FolderTree {
  path: string;
  name: string;
  own: number;
  total: number;
  samples: string[];
  children: FolderTreeNode[];
}

/** A persisted rule for one mapped sub-folder. */
export interface FolderRule {
  rel_path: string;
  mode: "keep" | "sublib" | "exclude";
  sub_library_id: number | null;
  tags: string[];
  removed: string[];
}

export interface FolderMapping {
  auto_tag_level: string;
  rules: FolderRule[];
}

/** One folder rule as the wizard sends it (carries the sub-library name). */
export interface FolderRuleInput {
  rel_path: string;
  mode: "keep" | "sublib" | "exclude";
  tags: string[];
  removed: string[];
  sub_name?: string | null;
}

export interface FolderMappingInput {
  auto_tag_level: string;
  rules: FolderRuleInput[];
  /** Optional rename of the parent library, applied before the mapping. */
  name?: string;
}

export interface LibraryCoverage {
  unhashed: number;
  unembedded: number;
  metrics_present: { id: string; count: number }[];
}

export interface QualityMetric {
  id: string;
  label: string;
}

/** One scan of the Index chain, as described by the backend catalogue. */
export interface IndexStep {
  key: string;
  label: string;
  short: string;
  models: string;
  cost: string;
  images_only: boolean;
  description: string;
  enabled: boolean;
}

export interface StepCount {
  done: number;
  total: number;
}

export type StepCounts = Record<string, StepCount>;

export interface IndexLibraryStatus {
  id: number;
  name: string;
  steps: StepCounts;
}

export interface IndexStatus {
  steps: IndexStep[];
  totals: StepCounts;
  libraries: IndexLibraryStatus[];
}

export interface LookalikeMember {
  key: string;
  name: string;
  thumb: string;
  quality: number | null;
  is_best: boolean;
}

export interface LookalikeResult {
  hashed_count: number;
  groups: { members: LookalikeMember[] }[];
}

export interface SystemDatabase {
  path: string;
  size_bytes: number;
  counts: Record<string, number>;
  backups: { filename: string; size_bytes: number }[];
}

export interface SystemRuntime {
  python: string;
  vram_total_gb: number | null;
  vram_used_gb: number | null;
  cuda: string | null;
  gpu: string | null;
  thumbnail_cache_bytes: number;
}

/** One Database-cleanup category's live orphan count and reclaimable size. */
export interface CleanupCount {
  count: number;
  bytes: number;
}

/** The four cleanup categories, keyed as the System view lists them. */
export interface CleanupReport {
  media: CleanupCount;
  captions: CleanupCount;
  dataset_captions: CleanupCount;
  claims: CleanupCount;
  quality: CleanupCount;
  embeddings: CleanupCount;
  index: CleanupCount;
  crops: CleanupCount;
  patches: CleanupCount;
  wm_backups: CleanupCount;
  thumbs: CleanupCount;
}

export type CleanupCategory = keyof CleanupReport;

/** The outcome of purging one cleanup category. */
export interface CleanupResult {
  purged: number;
  bytes: number;
  vacuumed: boolean;
}

export interface DbQueryResult {
  headers: string[];
  rows: (string | number | null)[][];
}

export interface AutobuildStudioConfig {
  framing_presets: { key: string; label: string }[];
  metrics: { id: string; label: string }[];
  libraries: { id: number; name: string }[];
  unhashed: number;
  unembedded: number;
  /** Whether the composition (depth) index step runs on this machine. */
  depth_enabled: boolean;
}

/** One reason chip shown under a pick's name (icon + short value + tip). */
export interface AutobuildReason {
  icon: string;
  label: string;
  title: string;
}

/** A pick's "borderline" flag — the material of the triage queue. */
export interface AutobuildFlag {
  kind: string;
  why: string;
}

export interface AutobuildPick {
  media_id: number;
  name: string;
  is_video: boolean;
  favorite: boolean;
  width: number | null;
  height: number | null;
  quality: number | null;
  subject: number;
  gain: number;
  bucket: string;
  cluster: number | null;
  reasons: AutobuildReason[];
  flag: AutobuildFlag | null;
  xy: [number, number] | null;
}

export interface AutobuildCluster {
  id: number;
  color: string;
  label: string;
  top_tags: string[];
  count: number;
  pct: number;
  media_ids: number[];
}

export interface AutobuildZone {
  x: number;
  y: number;
  r: number;
  count: number;
  top_tags: string[];
  why: string;
}

export interface AutobuildMapPoint {
  id: number;
  name: string;
  xy: [number, number] | null;
  role: "pick" | "seed";
  cluster: number | null;
}

export interface AutobuildStudioPreview {
  picks: AutobuildPick[];
  eligible: number;
  pool_size: number;
  matched: number;
  requested: number;
  shortfall: number;
  pref_before: number;
  pref_after: number;
  clusters: AutobuildCluster[];
  zones: AutobuildZone[];
  map: {
    width: number;
    height: number;
    /** The picks and the seeds. */
    points: AutobuildMapPoint[];
    /** Every other media of the pool, as parallel columns. */
    candidates: { ids: number[]; x: number[]; y: number[] };
    zones: AutobuildZone[];
  };
  /**
   * The Proximity view's fused resemblance graph over the picks: a sparse
   * edge list of `[a, b, dinoSim, depthSim]` tuples, materialised whenever
   * the fused `max(dinoSim, W·depthSim)` reaches `floor`. `dinoSim` is the
   * DINOv2 appearance cosine, `depthSim` the Depth-Anything V2 composition
   * cosine (0 when either endpoint lacks a depth signature). Node positions
   * and quality ride the pick cards; only the links live here.
   */
  proximity: {
    floor: number;
    edges: [number, number, number, number][];
  };
  /**
   * In-scope images (the build's own pool — the recipe's libraries and tag
   * filters already applied) with no Depth-Anything V2 composition signature
   * yet. Drives the Studio's composition advice, scoped to this build.
   */
  undepthed: number;
  /**
   * Locked/excluded recipe tags that no longer exist in the vocabulary (a
   * saved recipe naming a since-deleted tag). The engine ignores them so the
   * build is not silently emptied; the Studio surfaces them and drops them
   * from the recipe chips.
   */
  stale_tags: string[];
  dominant_tag: { name: string; share: number } | null;
  semantic_available: boolean;
  grade: string;
  score: number | null;
  pillars: {
    quality: number | null;
    diversity: number | null;
    hygiene: number;
    duplicates: number;
  };
  framing: {
    bucket: string;
    base: number;
    added: number;
    total: number;
    share: number;
    under: boolean;
  }[];
  size: {
    base: number;
    picked: number;
    total: number;
    min: number;
    max: number;
    percent: number;
    over: boolean;
  };
  advice: { tone: string; text: string }[];
}

export interface AutobuildSuggestedTag {
  name: string;
  pct: number;
}

export interface AutobuildNeighbor {
  media_id: number;
  name: string;
  cosine: number;
  quality: number | null;
  why: string;
}

export interface AutobuildUpgrade {
  out_media_id: number;
  out_name: string;
  out_quality: number | null;
  in_media_id: number;
  in_name: string;
  in_quality: number | null;
  reason: string;
  gain: number;
}

export interface AutobuildUpgrades {
  dataset_id: number;
  upgrades: AutobuildUpgrade[];
}

export interface JobSnapshot {
  id: string;
  type: string;
  name: string;
  sub: string;
  state: "queued" | "running" | "done" | "error" | "stopped";
  done: number;
  total: number;
  pct: number;
  error: string;
  /** Per-item problems the run survived, capped server-side. */
  warnings: string[];
  /** How many there really were (``warnings`` may be truncated). */
  warning_count: number;
  created_at: number;
  updated_at: number;
  /** Wall-clock start of the running phase (epoch seconds); null while queued. */
  started_at: number | null;
  /** Estimated seconds remaining, or null when not yet computable. */
  eta_seconds: number | null;
}

export interface ReviewVerdict {
  status: string;
  issues: { code: string; detail: string }[];
}

// -- SigLIP grounding ---------------------------------------------------------

/** The claim kinds the LLM tags its decomposition with. */
export type ClaimKind = "object" | "attribute" | "scene" | "count" | "spatial";

/**
 * The kinds SigLIP scores unreliably — it judges presence, not arithmetic
 * nor geometry. Their bars are shown amber and labelled indicative.
 * Mirrors `src.caption_claims.UNRELIABLE_KINDS`.
 */
export const UNRELIABLE_KINDS: ClaimKind[] = ["count", "spatial"];

/** One atomic caption claim with the score SigLIP gave it. */
export interface GroundedClaim {
  id: number;
  position: number;
  text: string;
  kind: ClaimKind;
  score: number;
  rejected: boolean;
}

/** A caption's stored grounding run. */
export interface CaptionGrounding {
  id: number;
  revision_id: number;
  model_id: string;
  created_at: string;
  claims: GroundedClaim[];
}

export interface CaptionGroundingResponse {
  grounding: CaptionGrounding | null;
  model_id: string;
  threshold: number;
}

/** A media tag with its SigLIP score (null when never grounded). */
export interface GroundedTag extends TagChipData {
  score: number | null;
}

export interface TagGroundingResponse {
  tags: GroundedTag[];
  model_id: string;
  threshold: number;
}

/**
 * One element of the modal, whichever mode it is in: a caption claim or a
 * tag, carrying the heat grid rebuilt for it. `heat` is base64 — one byte
 * per patch, row-major, `side * side` of them.
 */
export interface HeatElement {
  id: number;
  text?: string;
  name?: string;
  kind?: ClaimKind;
  score: number;
  rejected?: boolean;
  heat: string | null;
  side: number;
}

export interface HeatResponse {
  model_id: string;
  elements: HeatElement[];
}

export interface GroundingConfig {
  model_id: string;
  threshold_caption: number;
  threshold_tags: number;
  tag_prompt: string;
  /** Default claim-decomposition model; "" means "use the loaded VLM". */
  claim_model: string;
}

/** One SigLIP size tier as the Settings tab renders it. */
export interface GroundingSize {
  label: string;
  params: string;
  vram: string;
  resolutions: number[];
}

// -- Datasets → Quality report ------------------------------------------------

/** One labelled line inside a pillar card. */
export interface ReportRow {
  label: string;
  value: string;
  tone: "ok" | "warn" | "danger" | "info" | "muted" | "composition";
}

/** One scored pillar of the report (quality / diversity / hygiene). */
export interface ReportPillar {
  key: string;
  label: string;
  score: number | null;
  detail: string;
  rows: ReportRow[];
}

/** One bar of the quality histogram. */
export interface ReportBucket {
  label: string;
  count: number;
  midpoint: number;
}

/** One dot of the diversity map. */
export interface ReportMapPoint {
  id: number;
  name: string;
  x: number;
  y: number;
  cluster: number;
  outlier: boolean;
  near_dup: boolean;
  quality: number | null;
  width: number | null;
  height: number | null;
}

/**
 * One dot of the composition map — positioned in framing space (the 2-D
 * projection of the Depth-Anything V2 signature) and coloured by visual
 * `style` bucket, so re-skins (same framing, different style) read as
 * different colours inside one framing cluster.
 */
export interface CompositionMapPoint {
  id: number;
  name: string;
  x: number;
  y: number;
  framing: number;
  style: string;
  reskin: boolean;
  quality: number | null;
  width: number | null;
  height: number | null;
}

/** One suggestion of the recommendations card. */
export interface ReportRecommendation {
  head: string;
  body: string;
}

/** The per-image metric block of a near-duplicate comparison. */
export interface PairMetrics {
  id: number;
  name: string;
  width: number | null;
  height: number | null;
  quality: number | null;
  scores: Record<string, number>;
  sharpness: number | null;
  clipping: number | null;
  cleanliness: number | null;
}

export interface NearDupDetail {
  similarity: number;
  threshold: number;
  source: string;
  best_id: number;
  loser_id: number;
  metrics: PairMetrics[];
}

export interface LowQualityDetail {
  quality: number;
  mean: number | null;
  floor: number;
  scores: Record<string, number>;
  sharpness: number | null;
  clipping: number | null;
  cleanliness: number | null;
  gradient_share: number;
}

export interface OutlierDetail {
  distance: number;
  threshold: number;
  neighbors: { id: number; name: string; distance: number }[];
}

export interface CaptionDetail {
  text: string;
  codes: { code: string; detail: string }[];
  phrase: string | null;
}

interface IssueBase {
  key: string;
  media_ids: number[];
  names: string[];
  reason: string;
  metric: string;
  value: number;
  impact: number;
  fingerprint: string;
}

/** One actionable finding; ``kind`` narrows the inspector payload. */
export type ReportIssue =
  | (IssueBase & { kind: "near_dup"; detail: NearDupDetail })
  | (IssueBase & { kind: "low_quality"; detail: LowQualityDetail })
  | (IssueBase & { kind: "outlier"; detail: OutlierDetail })
  | (IssueBase & { kind: "caption"; detail: CaptionDetail });

export type IssueKind = ReportIssue["kind"];

/** The stored evaluation of one dataset. */
export interface DatasetReport {
  total: number;
  images: number;
  videos: number;
  missing: number;
  favorites: number;
  overall: number | null;
  grade: string;
  verdict: string;
  summary: string;
  weights: Record<string, number>;
  scorers: string[];
  pillars: ReportPillar[];
  distribution: ReportBucket[];
  map_points: ReportMapPoint[];
  clusters: number;
  spread: number;
  /** Composition map: one dot per depth-embedded media, empty without depth. */
  composition_map: CompositionMapPoint[];
  /** Re-skin id pairs (same framing, different style) drawn as teal links. */
  composition_links: [number, number][];
  /** Distinct framing clusters over the depth signatures. */
  framings: number;
  /** Number of re-skin pairs. */
  reskins: number;
  issues: ReportIssue[];
  recommendations: ReportRecommendation[];
  framing: [string, number, number, number | null][];
}

/** One toggle chip of the report toolbar. */
export interface ScorerChip {
  id: string;
  label: string;
  kind: "iqa" | "embedding";
  default: boolean;
  /** False when the index step feeding this scorer is off on this machine. */
  available: boolean;
}

export type ResolutionKind = "removed" | "ignored" | "recaptioned";

export interface IssueResolution {
  resolution: ResolutionKind;
  fingerprint: string;
  note: string;
  resolved_at: string;
}

export interface DatasetReportResponse {
  scorer_catalogue: ScorerChip[];
  resolutions: Record<string, IssueResolution>;
  report: DatasetReport | null;
  created_at: string | null;
  duration_s: number;
  scorers: string[];
  caption_type: string;
}

// -- Watermark Lab ----------------------------------------------------------

/** A zone is either still-detected or erased by a patch (v2 — no review). */
export type WatermarkStatus = "detected" | "patched";

/** The three self-contained Lab tabs. */
export type WatermarkTab = "media" | "watermarked" | "patched";

export type WatermarkDetector = "owlv2" | "yolo";

export interface WatermarkBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface WatermarkZone {
  id: number;
  media_id: number;
  box: WatermarkBox;
  status: WatermarkStatus;
  model: string | null;
  seed: number | null;
  score: number | null;
  patch_sha: string | null;
  detector: string | null;
  /** The OWLv2 text query that matched (null for YOLO/manual). */
  query: string | null;
  dilate_px: number;
  prompt: string | null;
  edit_ms: number | null;
  created_at: string;
  updated_at: string;
}

/** One media's watermark state, as the review panel and the /{id} route see it. */
export interface WatermarkMedia {
  media_id: number;
  status: WatermarkStatus | null;
  /** The patches were baked into the source file (reversible). */
  flattened: boolean;
  zones: WatermarkZone[];
  zone_count: number;
  score_min: number | null;
  models: string[];
  detectors: string[];
  name: string;
  thumb: string;
  is_video: boolean;
}

/** One inventory card: the media grid fields plus its watermark state. */
export interface WatermarkInventoryItem {
  media_id: number;
  key: string;
  name: string;
  thumb: string;
  width: number | null;
  height: number | null;
  quality: number | null;
  favorite: boolean;
  is_video: boolean;
  status: WatermarkStatus | null;
  flattened: boolean;
  zone_count: number;
  score_min: number | null;
  detectors: string[];
  models: string[];
  zones: WatermarkZone[];
}

export type WatermarkModel = "9b" | "4b";
export type WatermarkPrecision = "std" | "fp8" | "nvfp4";
export type WatermarkSource = "hf" | "local";
export type WatermarkResSide = "long" | "short";

export interface WatermarkTextEncoder {
  source: WatermarkSource;
  version: string;
  path: string;
}

export interface WatermarkPrefs {
  detector: WatermarkDetector;
  owlv2_model: string;
  owlv2_queries: string[];
  owlv2_confidence: number;
  confidence_min: number;
  model: WatermarkModel;
  precision: WatermarkPrecision;
  kv: boolean;
  source: WatermarkSource;
  local_model_path: string;
  text_encoder: WatermarkTextEncoder;
  prompt: string;
  max_res: number;
  res_side: WatermarkResSide;
  dilate_px: number;
  steps: number;
  guidance: number;
  tag_cleanup: boolean;
  tags_to_remove: string[];
  compare_mode: "slider" | "hover" | "zone";
  yolo_model: string;
}

export interface WatermarkConfig {
  prefs: WatermarkPrefs;
  media_total: number;
  owlv2_model_id: string;
  owlv2_models: { id: string; label: string }[];
  yolo_available: boolean;
  yolo_models: string[];
  yolo_models_dir: string;
  flux_available: boolean;
  flux_repo: string | null;
  flux_label: string;
  encoder_repo: string;
}

/** Residency of the FLUX.2 klein pipeline (it survives its own jobs). */
export interface WatermarkEngine {
  loaded: boolean;
  label: string | null;
}

export interface WatermarkInventory {
  items: WatermarkInventoryItem[];
  counts: Record<WatermarkTab, number>;
  total: number;
  tab: WatermarkTab;
}

// -- Rule-based caption review (the Review sub-tab) --------------------------

export type ReviewRuleKind = "det" | "text" | "vlm";
export type ReviewFindingStatus = "pending" | "accepted" | "rejected";

export interface ReviewRule {
  id: number;
  dataset_id: number;
  text: string;
  kind: ReviewRuleKind;
  needs_image: boolean;
  enabled: boolean;
  builtin: boolean;
}

export interface ReviewFinding {
  id: number;
  run_id: number;
  media_id: number;
  caption_type_id: number;
  rule_id: number | null;
  rule_kind: string;
  rule_text: string | null;
  note: string;
  caption_before: string;
  caption_after: string;
  status: ReviewFindingStatus;
  applied_caption: string | null;
  dataset_id: number;
  caption_type: string;
  key: string;
  /** Video clip or virtual alias — the wizard previews it with a player. */
  is_video: boolean;
  /** Pending only: nothing left to apply (fix already subsumed). */
  stale: boolean;
  /** Pending only: the fix overlaps text another accept already changed —
   * accepting takes the judge's version of that region. */
  conflict: boolean;
}

export interface ReviewCounts {
  pending: number;
  accepted: number;
  rejected: number;
}

export interface ReviewFindingsResponse {
  findings: ReviewFinding[];
  counts: ReviewCounts;
}

/** Counters returned by the caption search-and-replace routes. */
export interface CaptionReplaceCount {
  /** Total literal hits across the dataset's captions. */
  occurrences: number;
  /** How many captions carry at least one hit. */
  captions: number;
  /** How many captions were scanned. */
  media: number;
}
