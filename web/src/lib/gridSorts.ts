/**
 * The ordering keys the three media grids offer.
 *
 * Each value is what the API expects (see `GRID_SORTS` in
 * `server/routers/datasets` and `_SORTS` in `server/routers/medias`) — the
 * ranking runs in SQL because every grid pages in the database.
 */

export interface SortOption {
  value: string;
  label: string;
}

/**
 * The dataset-scoped grids (Caption, Datasets → Media). Their default is the
 * grid's own file-name order, each alias right after the media it frames.
 */
export const GRID_SORT_OPTIONS: SortOption[] = [
  { value: "default", label: "Sort · name" },
  { value: "quality_desc", label: "Sort · quality ↓" },
  { value: "dimension_desc", label: "Sort · dimensions ↓" },
  { value: "duration_desc", label: "Sort · duration ↓ longest" },
  { value: "duration_asc", label: "Sort · duration ↑ shortest" },
];

/**
 * The Caption grid, which additionally ranks by the reference-free caption
 * score (Score all captions, left panel) — of the caption *type* on screen,
 * so switching type re-ranks. Media whose caption was never scored land last
 * either way.
 */
export const CAPTION_SORT_OPTIONS: SortOption[] = [
  ...GRID_SORT_OPTIONS,
  { value: "caption_score_desc", label: "Sort · caption score ↓ best" },
  { value: "caption_score_asc", label: "Sort · caption score ↑ worst" },
];

/** The Media library, whose default has always been newest-first. */
export const LIBRARY_SORT_OPTIONS: SortOption[] = [
  { value: "date_desc", label: "Sort · newest" },
  { value: "quality_desc", label: "Sort · quality ↓" },
  { value: "dimension_desc", label: "Sort · dimensions ↓" },
  { value: "duration_desc", label: "Sort · duration ↓ longest" },
  { value: "duration_asc", label: "Sort · duration ↑ shortest" },
];
