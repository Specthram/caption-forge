/**
 * The Balance sunburst: one ring per depth, one annular sector per family.
 *
 * A child is drawn inside its parent's angular span, which is the intersection
 * rule made visible: a sub-family can only ever be a slice of its parent.
 *
 * What a ring measures is **exposure**, not headcount: a slice is as wide as
 * the repeats behind it, so the wheel reads as the train set a deploy would
 * write rather than as the folder it came from.
 *
 * Two readings live here. A slice wide enough carries its **share of the
 * parent** in its body; everything thinner would only produce leader lines
 * that tangle across rings, so the **centre** doubles as the readout — hover
 * a slice (or its legend row) and the middle spells out what it is. Hovering
 * highlights, it never selects: selection dims the rest to 0.25 and wins over
 * the softer 0.45 hover dim.
 */

import { colors, font } from "../../design/tokens";
import {
  DETACHED_MARK,
  SUNBURST,
  type SunburstSlice,
} from "../../lib/balance";

interface BalanceSunburstProps {
  slices: SunburstSlice[];
  /** The whole train set: every media's repeats, summed. */
  total: number;
  selected: string | null;
  hovered: string | null;
  onSelect: (key: string) => void;
  onHover: (key: string | null) => void;
}

export function BalanceSunburst({
  slices,
  total,
  selected,
  hovered,
  onSelect,
  onHover,
}: BalanceSunburstProps) {
  const readout = slices.find((slice) => slice.key === hovered) ?? null;
  return (
    <div
      style={{ position: "relative", width: 262, height: 262 }}
      onMouseLeave={() => onHover(null)}
    >
      <svg
        width={262}
        height={262}
        viewBox={`0 0 ${SUNBURST.size} ${SUNBURST.size}`}
        role="img"
        aria-label="Family distribution"
      >
        {slices.length === 0 && (
          <circle
            cx={SUNBURST.center}
            cy={SUNBURST.center}
            r={(SUNBURST.radius + SUNBURST.hole) / 2}
            fill="none"
            stroke={colors.borderControl}
            strokeWidth={(SUNBURST.radius - SUNBURST.hole) / 2}
          />
        )}
        {slices.map((slice) => {
          const isSelected = selected === slice.key;
          const isHovered = hovered === slice.key;
          return (
            <path
              key={slice.key}
              d={slice.path}
              fill={slice.color}
              opacity={opacityOf(slice.key, selected, hovered)}
              stroke={isSelected || isHovered ? colors.text : "none"}
              strokeWidth={isSelected || isHovered ? 1.5 : 0}
              style={{ cursor: "pointer" }}
              onClick={() => onSelect(slice.key)}
              onMouseEnter={() => onHover(slice.key)}
            >
              <title>{`${slice.label} — ${slice.count}`}</title>
            </path>
          );
        })}
        {slices
          .filter((slice) => slice.labelled)
          .map((slice) => (
            <text
              key={`label-${slice.key}`}
              x={slice.labelX}
              y={slice.labelY}
              textAnchor="middle"
              dominantBaseline="central"
              opacity={opacityOf(slice.key, selected, hovered)}
              style={{
                fontFamily: font.mono,
                fontSize: 8.5,
                fontWeight: 700,
                fill: slice.color === "#33363e" ? "#9a9ba2" : "#15161a",
                pointerEvents: "none",
              }}
            >
              {slice.detached ? DETACHED_MARK : ""}
              {Math.round(slice.percent)}%
            </text>
          ))}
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
            fontSize: 22,
            fontWeight: 700,
            color: colors.text,
          }}
        >
          {readout ? readout.count : total}
        </span>
        <span style={{ ...centreLine, color: colors.textSecondaryAlt }}>
          {readout ? readout.label : "train samples"}
        </span>
        {readout && (
          <span
            style={{
              ...centreLine,
              fontFamily: font.mono,
              fontSize: 9,
              color: colors.textMuted,
            }}
          >
            {Math.round(readout.percent)}% of {readout.of}
          </span>
        )}
      </div>
    </div>
  );
}

/**
 * A selection is a filter and dims hard; a hover is a pointer and dims soft.
 * When both are on, the selection wins — the highlight then lives in the
 * legend row's tint alone.
 */
function opacityOf(
  key: string,
  selected: string | null,
  hovered: string | null,
): number {
  if (selected) return selected === key ? 1 : 0.25;
  if (hovered) return hovered === key ? 1 : 0.45;
  return 1;
}

const centreLine = {
  maxWidth: 84,
  overflow: "hidden",
  textOverflow: "ellipsis",
  whiteSpace: "nowrap",
  fontSize: 10.5,
} as const;
