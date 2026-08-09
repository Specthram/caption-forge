/**
 * The ordering control the three media grids share: a select plus, while a
 * duration sort is active, a mono note reading the span of what is on screen.
 *
 * Ordering is a *server* concern here — the grids page in the database, so
 * the value goes into the query and the page comes back already ranked. The
 * note therefore describes the current page, not the whole set, and says so
 * by only ever quoting a shortest → longest span.
 */

import { colors, font } from "../../design/tokens";
import { durationNote, isDurationSort } from "../../lib/duration";
import type { SortOption } from "../../lib/gridSorts";

const selectStyle = {
  padding: "4px 7px",
  borderRadius: 6,
  border: `1px solid ${colors.borderControl}`,
  background: colors.input,
  color: colors.text,
  fontSize: 11.5,
} as const;

export function GridSortControl({
  value,
  onChange,
  options,
  durations,
  noteSuffix = "",
}: {
  value: string;
  onChange: (sort: string) => void;
  options: SortOption[];
  /** The page's video durations in seconds — the note's material. */
  durations: number[];
  /** Appended to the note; the dataset grid adds its alias caveat. */
  noteSuffix?: string;
}) {
  return (
    <>
      <select
        value={value}
        onChange={(event) => onChange(event.target.value)}
        style={selectStyle}
      >
        {options.map((option) => (
          <option key={option.value} value={option.value}>
            {option.label}
          </option>
        ))}
      </select>
      {isDurationSort(value) && (
        <span
          style={{
            fontFamily: font.mono,
            fontSize: 9.5,
            color: colors.clip,
            whiteSpace: "nowrap",
          }}
        >
          {durationNote(durations, noteSuffix)}
        </span>
      )}
    </>
  );
}
