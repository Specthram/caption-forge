/**
 * UI state store (Zustand): current view, focus, overlays, the shared grid
 * preferences and each workspace's own browsing state. Server data lives in
 * TanStack Query, not here — this store only holds interaction state.
 *
 * Everything a user *navigated to* is persisted to `localStorage` so a page
 * refresh lands exactly where they left off: the view, the active dataset and
 * caption type, the filters and sorts, the page of each grid, the focused
 * card. What is merely *open* is not: the overlays (zoom, crop, grounding,
 * compare), the jobs drawer and the search palette all reopen closed — a
 * refresh with a modal up should not trap the user back in it.
 *
 * A persisted id can go stale between sessions (the dataset, library or media
 * it names may have been deleted). Every view therefore validates what it
 * restores against the server's answer and falls back — see the effects in
 * `DatasetsView`, `LibrariesView`, `TagsView`, and the detail panels, which
 * drop a focus whose media no longer resolves.
 */

import { create } from "zustand";
import { persist } from "zustand/middleware";
import type {
  ClipInfo,
  ClipRange,
  CropRatio,
  CropRect,
  ViewId,
  WatermarkTab,
} from "../api/types";
import type { SelectedTag } from "../components/molecules/TagFilter";

/**
 * The segment a zoomed *video alias* actually is: its in/out points and its
 * rectangle. The file behind `src` is the whole source video, so without
 * this the lightbox would play footage the alias does not contain.
 */
export interface ZoomClip {
  range: ClipRange;
  rect: CropRect | null;
  /** The alias's own pixel size — the rectangle cut out of the source. */
  width: number | null;
  height: number | null;
}

interface ZoomState {
  open: boolean;
  src: string | null;
  name: string;
  isVideo: boolean;
  clip: ZoomClip | null;
  scale: number;
  tx: number;
  ty: number;
}

interface CompareState {
  open: boolean;
  leftSrc: string;
  rightSrc: string;
  leftName: string;
  rightName: string;
  scale: number;
  tx: number;
  ty: number;
}

/**
 * The grounding modal's session state.
 *
 * `mode` decides everything the modal shows: `caption` scores the focused
 * caption's LLM-extracted claims, `media` scores the focused media's tags.
 * `threshold` starts from the Settings value and is a live slider — nothing
 * is re-scored when it moves, only re-read (see the backend note: scores are
 * stored raw, the threshold is applied on read).
 */
interface GroundingState {
  open: boolean;
  mode: "caption" | "media";
  /** The media key the modal was opened on. */
  key: string | null;
  name: string;
  threshold: number;
  /** Element id under the cursor, whose heat map is shown at full strength. */
  hover: number | null;
  /** Whether the union of every validated element's heat is shown instead. */
  coverage: boolean;
}

/**
 * The crop overlay's session state.
 *
 * `mediaId` is always the *source* image being framed, never a crop:
 * re-editing a crop opens the overlay on its parent with `editId` set. `rect`
 * is in percentages of the source; `zoom` pans/scales the viewport only and
 * never touches the rectangle; `confirm` switches to the replace/beside
 * dialog once a NEW rectangle is validated.
 */
interface CropState {
  open: boolean;
  mediaId: number | null;
  /** The crop being re-framed, or null when a new one is being drawn. */
  editId: number | null;
  rect: CropRect;
  ratio: CropRatio;
  confirm: boolean;
  zoom: { z: number; tx: number; ty: number };
}

/**
 * The video-alias editor's session state.
 *
 * Deliberately thin: only what *opening* the editor needs. `mediaId` is
 * always the source video, never a clip — re-editing a segment opens the
 * editor on its parent with `editId` set and `seed` carrying the segment's
 * current definition. Everything the editor then mutates (the range, the
 * playhead, the rectangle, the window) is local to it: the playhead moves
 * sixty times a second during playback, and pushing that through the global
 * store would re-render every subscriber of it.
 */
interface VideoAliasState {
  open: boolean;
  mediaId: number | null;
  /** The clip being re-edited, or null when a new segment is being cut. */
  editId: number | null;
  seed: ClipInfo | null;
}

/**
 * The Watermark Lab overlay's session state (v2 — fully self-contained).
 *
 * `open` mounts the Lab; `focusKey` is the media whose review panel is shown
 * (null = inventory only). `initialTab` is the tab to land on when an entry
 * point opens the Lab focused on a media (e.g. its side-panel encart opens it
 * on the media's current tab). Like every overlay it reopens closed after a
 * refresh — not persisted.
 */
interface WatermarkState {
  open: boolean;
  focusKey: string | null;
  initialTab: WatermarkTab | null;
}

/** The Datasets workspace's own browsing state. */
interface DatasetsViewState {
  tab: "media" | "quality" | "caption" | "balance";
  page: number;
  focusKey: string | null;
  /** "all" | "img" | "vid" — the grid's media-type filter. */
  mediaType: string;
  /**
   * The grid's ordering key, ranked server-side (the grid pages in the
   * database): `default` is file-name order, each alias right after the media
   * it frames. Independent of the Caption grid's own sort.
   */
  sort: string;
}

/** The Media workspace's filters, sort and page. */
interface MediaViewState {
  include: SelectedTag[];
  exclude: SelectedTag[];
  match: string;
  favOnly: boolean;
  sort: string;
  page: number;
  /** "all" | "img" | "vid" — the grid's media-type filter. */
  mediaType: string;
}

/** The Watermark Lab's persisted filter (tags/match/sort/favorites). */
interface WatermarkViewState {
  include: SelectedTag[];
  exclude: SelectedTag[];
  match: string;
  favOnly: boolean;
  sort: string;
}

/** The Libraries workspace's selected source and page. */
interface LibrariesViewState {
  activeId: number | null;
  page: number;
}

/** The Tags workspace's selected category. */
interface TagsViewState {
  activeId: number | null;
}

/** The Review wizard overlay (full-screen keyboard triage of the queue). */
interface ReviewWizardState {
  open: boolean;
  /** Index into the pending queue the wizard is positioned on. */
  index: number;
}

/**
 * The Balance tab's browsing state: which family of the sunburst is selected
 * (a node id, or "none" for what no family matched) and which page of that
 * family's media the grid is on. The "show hidden media" switch is
 * deliberately NOT here: it is a momentary check, not a place.
 */
interface BalanceViewState {
  sel: string | null;
  page: number;
}

/** The full-screen caption editor overlay. */
interface CaptionEditorState {
  open: boolean;
  key: string | null;
}

interface UiState {
  view: ViewId;
  datasetId: number | null;
  captionType: string;
  reviewFilter: string;
  qualityMetric: string;
  /** Search & replace "find" term — live-filters the caption grid. */
  captionSearch: string;
  /** Whether that live search is case-insensitive (mirrors the S&R toggle). */
  captionSearchIgnoreCase: boolean;
  /** The Caption gallery's ordering key — see `DatasetsViewState.sort`. */
  captionSort: string;
  page: number;
  focusKey: string | null;
  /** Caption workspace sub-tab: the gallery or the rule-based Review queue. */
  captionTab: "caption" | "review";
  /** Detail panel width in px (drag handle on its left edge, 280–560). */
  panelWidth: number;
  /**
   * Composer: blow a candidate up while the cursor rests on it. A way of
   * working rather than a place, so it is persisted like the filters and
   * survives the modal being closed.
   */
  composerHoverZoom: boolean;
  reviewWizard: ReviewWizardState;
  captionEditor: CaptionEditorState;
  /**
   * The "Versions" overlay: open, and which media of the caption grid page
   * its tree starts on (null = the first card).
   */
  captionVersions: { open: boolean; focusKey: string | null };
  /** A single-media review job id awaiting completion (auto-opens wizard). */
  pendingReviewJob: string | null;
  /** The Media view's focused card — set from outside when a report
   *  inspector navigates to "Open in Media". */
  mediaFocusKey: string | null;

  /** The Datasets workspace's Balance tab. */
  tagBalanceView: BalanceViewState;
  /** The Deploy workspace's selected dataset. */
  deployView: { datasetId: number | null };
  datasetsView: DatasetsViewState;
  mediaView: MediaViewState;
  watermarkView: WatermarkViewState;
  librariesView: LibrariesViewState;
  tagsView: TagsViewState;

  jobsOpen: boolean;
  searchOpen: boolean;
  grounding: GroundingState;
  crop: CropState;
  videoAlias: VideoAliasState;
  zoom: ZoomState;
  compare: CompareState;
  watermark: WatermarkState;

  setView: (view: ViewId) => void;
  setDataset: (id: number | null) => void;
  setCaptionType: (type: string) => void;
  setCaptionTab: (tab: "caption" | "review") => void;
  setTagBalanceView: (partial: Partial<BalanceViewState>) => void;
  setDeployView: (partial: { datasetId: number | null }) => void;
  setPanelWidth: (width: number) => void;
  setComposerHoverZoom: (on: boolean) => void;
  openReviewWizard: (index?: number) => void;
  closeReviewWizard: () => void;
  setReviewWizard: (partial: Partial<ReviewWizardState>) => void;
  openCaptionEditor: (key: string) => void;
  closeCaptionEditor: () => void;
  openCaptionVersions: (key: string | null) => void;
  closeCaptionVersions: () => void;
  setPendingReviewJob: (jobId: string | null) => void;
  setReviewFilter: (filter: string) => void;
  setQualityMetric: (metric: string) => void;
  setCaptionSort: (sort: string) => void;
  setCaptionSearch: (partial: {
    search?: string;
    ignoreCase?: boolean;
  }) => void;
  setPage: (page: number) => void;
  setFocus: (key: string | null) => void;
  setMediaFocus: (key: string | null) => void;

  setDatasetsView: (partial: Partial<DatasetsViewState>) => void;
  setMediaView: (partial: Partial<MediaViewState>) => void;
  setWatermarkView: (partial: Partial<WatermarkViewState>) => void;
  setLibrariesView: (partial: Partial<LibrariesViewState>) => void;
  setTagsView: (partial: Partial<TagsViewState>) => void;

  toggleJobs: (open?: boolean) => void;
  toggleSearch: (open?: boolean) => void;
  openGrounding: (
    mode: "caption" | "media",
    key: string,
    name: string,
    threshold: number,
  ) => void;
  closeGrounding: () => void;
  setGrounding: (partial: Partial<GroundingState>) => void;
  openCrop: (
    mediaId: number,
    edit?: { id: number; rect: CropRect; ratio: CropRatio },
  ) => void;
  closeCrop: () => void;
  setCrop: (partial: Partial<CropState>) => void;
  openVideoAlias: (
    mediaId: number,
    edit?: { id: number; clip: ClipInfo },
  ) => void;
  closeVideoAlias: () => void;
  openZoom: (
    src: string,
    name: string,
    isVideo?: boolean,
    clip?: ZoomClip | null,
  ) => void;
  closeZoom: () => void;
  setZoom: (partial: Partial<ZoomState>) => void;
  openCompare: (
    leftSrc: string,
    leftName: string,
    rightSrc: string,
    rightName: string,
  ) => void;
  closeCompare: () => void;
  setCompare: (partial: Partial<CompareState>) => void;
  openWatermark: (
    focusKey?: string | null,
    initialTab?: WatermarkTab | null,
  ) => void;
  closeWatermark: () => void;
  setWatermark: (partial: Partial<WatermarkState>) => void;
}

const CLOSED_ZOOM: ZoomState = {
  open: false,
  src: null,
  name: "",
  isVideo: false,
  clip: null,
  scale: 1,
  tx: 0,
  ty: 0,
};

const CLOSED_GROUNDING: GroundingState = {
  open: false,
  mode: "caption",
  key: null,
  name: "",
  threshold: 55,
  hover: null,
  coverage: false,
};

/** A fresh rectangle: a centred frame the user drags into place. */
const DEFAULT_RECT: CropRect = { x: 14, y: 12, w: 58, h: 58 };

const CLOSED_CROP: CropState = {
  open: false,
  mediaId: null,
  editId: null,
  rect: DEFAULT_RECT,
  ratio: "free",
  confirm: false,
  zoom: { z: 1, tx: 0, ty: 0 },
};

const CLOSED_VIDEO_ALIAS: VideoAliasState = {
  open: false,
  mediaId: null,
  editId: null,
  seed: null,
};

const CLOSED_COMPARE: CompareState = {
  open: false,
  leftSrc: "",
  rightSrc: "",
  leftName: "",
  rightName: "",
  scale: 1,
  tx: 0,
  ty: 0,
};

const DEFAULT_DATASETS_VIEW: DatasetsViewState = {
  tab: "media",
  page: 1,
  focusKey: null,
  mediaType: "all",
  sort: "default",
};

const DEFAULT_MEDIA_VIEW: MediaViewState = {
  include: [],
  exclude: [],
  match: "all",
  favOnly: false,
  sort: "date_desc",
  page: 1,
  mediaType: "all",
};

const DEFAULT_WATERMARK_VIEW: WatermarkViewState = {
  include: [],
  exclude: [],
  match: "all",
  favOnly: false,
  sort: "date_desc",
};

/** Apply a Balance-view patch: a changed slice rewinds to the first page. */
function mergeBalanceView(
  current: BalanceViewState,
  partial: Partial<BalanceViewState>,
): BalanceViewState {
  return {
    ...current,
    ...partial,
    page: partial.page ?? (partial.sel !== undefined ? 1 : current.page),
  };
}

export const useUiStore = create<UiState>()(
  persist(
    (set) => ({
      view: "caption",
      datasetId: null,
      captionType: "txt",
      reviewFilter: "all",
      qualityMetric: "average",
      captionSearch: "",
      captionSearchIgnoreCase: true,
      captionSort: "default",
      page: 1,
      focusKey: null,
      mediaFocusKey: null,
      captionTab: "caption",
      panelWidth: 320,
      composerHoverZoom: false,
      reviewWizard: { open: false, index: 0 },
      captionEditor: { open: false, key: null },
      captionVersions: { open: false, focusKey: null },
      pendingReviewJob: null,

      tagBalanceView: { sel: null, page: 1 },
      deployView: { datasetId: null },
      datasetsView: DEFAULT_DATASETS_VIEW,
      mediaView: DEFAULT_MEDIA_VIEW,
      watermarkView: DEFAULT_WATERMARK_VIEW,
      librariesView: { activeId: null, page: 1 },
      tagsView: { activeId: null },

      jobsOpen: false,
      searchOpen: false,
      grounding: CLOSED_GROUNDING,
      crop: CLOSED_CROP,
      videoAlias: CLOSED_VIDEO_ALIAS,
      zoom: CLOSED_ZOOM,
      compare: CLOSED_COMPARE,
      watermark: { open: false, focusKey: null, initialTab: null },

      setView: (view) => set({ view }),
      // Switching dataset invalidates both grids that page through it.
      setDataset: (datasetId) =>
        set({
          datasetId,
          page: 1,
          focusKey: null,
          datasetsView: DEFAULT_DATASETS_VIEW,
        }),
      setCaptionType: (captionType) => set({ captionType }),
      setCaptionTab: (captionTab) => set({ captionTab }),
      setPanelWidth: (panelWidth) =>
        set({ panelWidth: Math.max(280, Math.min(560, panelWidth)) }),
      setComposerHoverZoom: (composerHoverZoom) => set({ composerHoverZoom }),
      openReviewWizard: (index = 0) =>
        set({ reviewWizard: { open: true, index } }),
      closeReviewWizard: () =>
        set((state) => ({
          reviewWizard: { ...state.reviewWizard, open: false },
        })),
      setReviewWizard: (partial) =>
        set((state) => ({
          reviewWizard: { ...state.reviewWizard, ...partial },
        })),
      openCaptionEditor: (key) => set({ captionEditor: { open: true, key } }),
      closeCaptionEditor: () =>
        set({ captionEditor: { open: false, key: null } }),
      openCaptionVersions: (focusKey) =>
        set({ captionVersions: { open: true, focusKey } }),
      closeCaptionVersions: () =>
        set({ captionVersions: { open: false, focusKey: null } }),
      setPendingReviewJob: (pendingReviewJob) => set({ pendingReviewJob }),
      setReviewFilter: (reviewFilter) => set({ reviewFilter, page: 1 }),
      setQualityMetric: (qualityMetric) => set({ qualityMetric }),
      // A re-ordered grid makes the current page meaningless: back to page 1.
      setCaptionSort: (captionSort) => set({ captionSort, page: 1 }),
      // A changed search narrows the grid, so reset to its first page.
      setCaptionSearch: (partial) =>
        set((state) => ({
          captionSearch: partial.search ?? state.captionSearch,
          captionSearchIgnoreCase:
            partial.ignoreCase ?? state.captionSearchIgnoreCase,
          page: 1,
        })),
      setPage: (page) => set({ page }),
      setFocus: (focusKey) => set({ focusKey }),
      setMediaFocus: (mediaFocusKey) => set({ mediaFocusKey }),

      // A changed slice makes the current page meaningless: back to page 1.
      setTagBalanceView: (partial) =>
        set((state) => ({
          tagBalanceView: mergeBalanceView(state.tagBalanceView, partial),
        })),

      setDeployView: (partial) =>
        set((state) => ({ deployView: { ...state.deployView, ...partial } })),

      setDatasetsView: (partial) =>
        set((state) => ({
          datasetsView: { ...state.datasetsView, ...partial },
        })),
      setMediaView: (partial) =>
        set((state) => ({ mediaView: { ...state.mediaView, ...partial } })),
      setWatermarkView: (partial) =>
        set((state) => ({
          watermarkView: { ...state.watermarkView, ...partial },
        })),
      setLibrariesView: (partial) =>
        set((state) => ({
          librariesView: { ...state.librariesView, ...partial },
        })),
      setTagsView: (partial) =>
        set((state) => ({ tagsView: { ...state.tagsView, ...partial } })),

      toggleJobs: (open) =>
        set((state) => ({ jobsOpen: open ?? !state.jobsOpen })),
      toggleSearch: (open) =>
        set((state) => ({ searchOpen: open ?? !state.searchOpen })),
      openGrounding: (mode, key, name, threshold) =>
        set({
          grounding: {
            ...CLOSED_GROUNDING,
            open: true,
            mode,
            key,
            name,
            threshold,
          },
        }),
      closeGrounding: () => set({ grounding: CLOSED_GROUNDING }),
      setGrounding: (partial) =>
        set((state) => ({ grounding: { ...state.grounding, ...partial } })),
      openCrop: (mediaId, edit) =>
        set({
          crop: {
            ...CLOSED_CROP,
            open: true,
            mediaId,
            editId: edit?.id ?? null,
            rect: edit?.rect ?? DEFAULT_RECT,
            ratio: edit?.ratio ?? "free",
          },
        }),
      closeCrop: () => set({ crop: CLOSED_CROP }),
      setCrop: (partial) =>
        set((state) => ({ crop: { ...state.crop, ...partial } })),
      openVideoAlias: (mediaId, edit) =>
        set({
          videoAlias: {
            open: true,
            mediaId,
            editId: edit?.id ?? null,
            seed: edit?.clip ?? null,
          },
        }),
      closeVideoAlias: () => set({ videoAlias: CLOSED_VIDEO_ALIAS }),
      openZoom: (src, name, isVideo = false, clip = null) =>
        set({ zoom: { ...CLOSED_ZOOM, open: true, src, name, isVideo, clip } }),
      closeZoom: () => set({ zoom: CLOSED_ZOOM }),
      setZoom: (partial) =>
        set((state) => ({ zoom: { ...state.zoom, ...partial } })),
      openCompare: (leftSrc, leftName, rightSrc, rightName) =>
        set({
          compare: {
            ...CLOSED_COMPARE,
            open: true,
            leftSrc,
            leftName,
            rightSrc,
            rightName,
          },
        }),
      closeCompare: () => set({ compare: CLOSED_COMPARE }),
      setCompare: (partial) =>
        set((state) => ({ compare: { ...state.compare, ...partial } })),
      openWatermark: (focusKey, initialTab) =>
        set({
          watermark: {
            open: true,
            focusKey: focusKey ?? null,
            initialTab: initialTab ?? null,
          },
        }),
      closeWatermark: () =>
        set({
          watermark: {
            open: false,
            focusKey: null,
            initialTab: null,
          },
        }),
      setWatermark: (partial) =>
        set((state) => ({ watermark: { ...state.watermark, ...partial } })),
    }),
    {
      name: "cf-ui",
      version: 4,
      // A persisted view slice replaces its default wholesale, so an older
      // store (written before the grids' media-type filter, or before their
      // sort key) would restore an undefined `mediaType`/`sort`. Fill the new
      // keys in without dropping the filters the user already had. Version 4
      // dropped the Caption workspace's own Balance tab (Balance now lives in
      // Datasets only), so a store parked on it comes back on the gallery.
      migrate: (persisted, version) => {
        const state = persisted as Partial<UiState>;
        const captionTab =
          state.captionTab === "review" ? "review" : "caption";
        if (version >= 3) return { ...state, captionTab } as UiState;
        return {
          ...state,
          captionTab,
          captionSort: state.captionSort ?? "default",
          datasetsView: { ...DEFAULT_DATASETS_VIEW, ...state.datasetsView },
          mediaView: { ...DEFAULT_MEDIA_VIEW, ...state.mediaView },
        } as UiState;
      },
      // Where the user *is*, never what happens to be *open*: an overlay,
      // the jobs drawer and the search palette all come back closed.
      partialize: (state) => ({
        view: state.view,
        datasetId: state.datasetId,
        captionType: state.captionType,
        reviewFilter: state.reviewFilter,
        qualityMetric: state.qualityMetric,
        captionSort: state.captionSort,
        page: state.page,
        focusKey: state.focusKey,
        mediaFocusKey: state.mediaFocusKey,
        captionTab: state.captionTab,
        panelWidth: state.panelWidth,
        composerHoverZoom: state.composerHoverZoom,
        tagBalanceView: state.tagBalanceView,
        deployView: state.deployView,
        datasetsView: state.datasetsView,
        mediaView: state.mediaView,
        watermarkView: state.watermarkView,
        librariesView: state.librariesView,
        tagsView: state.tagsView,
      }),
    },
  ),
);
