/**
 * The Balance donut: one annular sector per bucket, clickable to filter.
 *
 * Selecting a slice dims every other one instead of hiding them — the shape
 * of the distribution has to stay readable while a filter is on.
 */

import { colors, font } from "../../design/tokens";
import { DONUT, type DonutSlice } from "../../lib/balance";

interface BalanceDonutProps {
  slices: DonutSlice[];
  total: number;
  selected: string | null;
  onSelect: (key: string) => void;
}

export function BalanceDonut({
  slices,
  total,
  selected,
  onSelect,
}: BalanceDonutProps) {
  return (
    <div style={{ position: "relative", width: 236, height: 236 }}>
      <svg
        width={236}
        height={236}
        viewBox={`0 0 ${DONUT.size} ${DONUT.size}`}
        role="img"
        aria-label="Word-group distribution"
      >
        {slices.length === 0 && (
          <circle
            cx={DONUT.center}
            cy={DONUT.center}
            r={(DONUT.outer + DONUT.inner) / 2}
            fill="none"
            stroke={colors.borderControl}
            strokeWidth={DONUT.outer - DONUT.inner}
          />
        )}
        {slices.map((slice) => {
          const isSelected = selected === slice.key;
          return (
            <path
              key={slice.key}
              d={slice.path}
              fill={slice.color}
              opacity={selected && !isSelected ? 0.3 : 1}
              stroke={isSelected ? colors.text : "none"}
              strokeWidth={isSelected ? 1.5 : 0}
              style={{ cursor: "pointer" }}
              onClick={() => onSelect(slice.key)}
            >
              <title>{`${slice.label} — ${slice.count}`}</title>
            </path>
          );
        })}
      </svg>
      <div
        style={{
          position: "absolute",
          inset: 0,
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
          pointerEvents: "none",
        }}
      >
        <span
          style={{
            fontFamily: font.mono,
            fontSize: 26,
            fontWeight: 700,
            color: colors.text,
          }}
        >
          {total}
        </span>
        <span style={{ fontSize: 11, color: colors.textMuted }}>media</span>
      </div>
    </div>
  );
}
