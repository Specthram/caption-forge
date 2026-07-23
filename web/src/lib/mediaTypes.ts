/**
 * Media-type filter values shared by the Media and Datasets grids.
 *
 * The values mirror the backend's `media_type` query parameter (see
 * `src.sqlite_store.base.MEDIA_TYPE_*`).
 */
export const MEDIA_TYPES = [
  { value: "all", label: "All types" },
  { value: "img", label: "Images" },
  { value: "vid", label: "Videos" },
];
