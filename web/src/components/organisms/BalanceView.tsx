/**
 * The Caption workspace's Balance sub-tab: how the dataset's captions spread
 * across the user's word groups.
 *
 * The left rail holds the groups; the donut and its legend show the buckets a
 * media can land in — one group, a *mixed* combination (an anomaly worth
 * fixing), or "no match". Clicking a slice filters the grid below to exactly
 * that bucket. Everything is live: an edited caption or tag re-buckets its
 * media without a refresh, because the caption mutations drop these queries.
 */

import { useEffect, useMemo, useState } from "react";
import {
  useBalanceDistribution,
  useBalanceGrid,
  useBalanceGroups,
} from "../../api/hooks";
import type { BalanceBucket, BalanceCard } from "../../api/types";
import { Toggle } from "../atoms";
import { colors, font, radii } from "../../design/tokens";
import {
  bucketColorMap,
  donutSlices,
  groupColorMap,
  sharePercent,
} from "../../lib/balance";
import { BalanceDonut } from "../molecules/BalanceDonut";
import { BalanceGroupsPanel } from "./BalanceGroupsPanel";
import { useUiStore } from "../../store/uiStore";

const PAGE_SIZE = 40;

export function BalanceView() {
  const datasetId = useUiStore((state) => state.datasetId);
  const captionType = useUiStore((state) => state.captionType);
  const qualityMetric = useUiStore((state) => state.qualityMetric);
  const sel = useUiStore((state) => state.balanceView.sel);
  const page = useUiStore((state) => state.balanceView.page);
  const setBalanceView = useUiStore((state) => state.setBalanceView);
  const [includeHidden, setIncludeHidden] = useState(false);

  const groups = useBalanceGroups(datasetId);
  const distribution = useBalanceDistribution(
    datasetId,
    captionType,
    includeHidden,
  );
  const grid = useBalanceGrid(
    {
      dataset_id: datasetId ?? 0,
      caption_type: captionType,
      bucket: sel ?? "",
      include_hidden: includeHidden,
      offset: (page - 1) * PAGE_SIZE,
      limit: PAGE_SIZE,
      quality_metric: qualityMetric,
    },
    datasetId != null,
  );

  const data = distribution.data;
  const buckets = useMemo(() => data?.buckets ?? [], [data]);
  const colorByKey = useMemo(
    () => bucketColorMap(buckets, data?.groups ?? []),
    [buckets, data],
  );
  const slices = useMemo(
    () => donutSlices(buckets, data?.total ?? 0, colorByKey),
    [buckets, data, colorByKey],
  );
  const colorByGroup = useMemo(
    () => groupColorMap(data?.groups ?? []),
    [data],
  );

  // A selection is keyed by a group combination: edits can dissolve it. Drop
  // it as soon as the bucket is gone rather than showing an empty grid.
  useEffect(() => {
    if (!sel || !data) return;
    if (!buckets.some((bucket) => bucket.key === sel)) {
      setBalanceView({ sel: null });
    }
  }, [sel, data, buckets, setBalanceView]);

  if (datasetId == null) {
    return <Empty text="Select a dataset to start." />;
  }

  const total = grid.data?.total ?? 0;
  const pageCount = Math.max(1, Math.ceil(total / PAGE_SIZE));
  const selected = buckets.find((bucket) => bucket.key === sel) ?? null;
  const firstMixed = buckets.find((bucket) => bucket.kind === "mixed") ?? null;
  const toggle = (key: string) =>
    setBalanceView({ sel: sel === key ? null : key });

  return (
    <div style={{ display: "flex", flex: 1, minHeight: 0 }}>
      <BalanceGroupsPanel
        datasetId={datasetId}
        distribution={data}
        groups={groups.data?.groups ?? []}
      />

      <div
        style={{
          flex: 1,
          minWidth: 0,
          display: "flex",
          flexDirection: "column",
          overflowY: "auto",
          padding: "16px 18px",
          gap: 16,
        }}
      >
        <div style={{ display: "flex", flexWrap: "wrap", gap: 28 }}>
          <BalanceDonut
            slices={slices}
            total={data?.total ?? 0}
            selected={sel}
            onSelect={toggle}
          />
          <div
            style={{
              flex: 1,
              minWidth: 260,
              maxWidth: 440,
              display: "flex",
              flexDirection: "column",
              gap: 3,
            }}
          >
            {buckets.length === 0 && (
              <span style={{ fontSize: 11.5, color: colors.textFaint }}>
                Add a word group to see the distribution.
              </span>
            )}
            {buckets.map((bucket) => (
              <LegendRow
                key={bucket.key}
                bucket={bucket}
                color={colorByKey[bucket.key]}
                total={data?.total ?? 0}
                selected={sel === bucket.key}
                onClick={() => toggle(bucket.key)}
              />
            ))}
          </div>
        </div>

        {firstMixed && !sel && (
          <AnomalyBanner
            count={data?.mixed_media ?? 0}
            onView={() => setBalanceView({ sel: firstMixed.key })}
          />
        )}

        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <span style={{ fontSize: 12, fontWeight: 700, color: colors.text }}>
            {selected
              ? `${selected.label} — ${total} media`
              : `All media — ${total}`}
          </span>
          {sel && (
            <button
              onClick={() => setBalanceView({ sel: null })}
              style={{
                border: "none",
                background: "transparent",
                color: colors.accent,
                fontSize: 11,
                fontWeight: 600,
                cursor: "pointer",
                padding: 0,
              }}
            >
              ✕ Clear filter
            </button>
          )}
          <div style={{ flex: 1 }} />
          <label
            style={{
              display: "flex",
              alignItems: "center",
              gap: 6,
              fontSize: 10.5,
              color: colors.textMuted,
            }}
          >
            <Toggle checked={includeHidden} onChange={setIncludeHidden} />
            Show hidden ({data?.hidden ?? 0})
          </label>
          <span style={{ fontSize: 10, color: colors.textFaint }}>
            Live — counts follow caption edits
          </span>
        </div>

        {total === 0 ? (
          <Empty text="No media in this slice." />
        ) : (
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fill, minmax(132px, 1fr))",
              gap: 10,
            }}
          >
            {grid.data?.items.map((card) => (
              <BalanceTile
                key={card.key}
                card={card}
                colorByGroup={colorByGroup}
              />
            ))}
          </div>
        )}

        {pageCount > 1 && (
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              gap: 12,
              fontFamily: font.mono,
              fontSize: 12,
              color: colors.text,
            }}
          >
            <button
              disabled={page <= 1}
              onClick={() => setBalanceView({ page: page - 1 })}
              style={pagerButton}
            >
              ‹
            </button>
            <span>
              {page} / {pageCount}
            </span>
            <button
              disabled={page >= pageCount}
              onClick={() => setBalanceView({ page: page + 1 })}
              style={pagerButton}
            >
              ›
            </button>
          </div>
        )}
      </div>
    </div>
  );
}

function LegendRow({
  bucket,
  color,
  total,
  selected,
  onClick,
}: {
  bucket: BalanceBucket;
  color: string;
  total: number;
  selected: boolean;
  onClick: () => void;
}) {
  return (
    <button
      onClick={onClick}
      style={{
        display: "flex",
        alignItems: "center",
        gap: 8,
        width: "100%",
        padding: "6px 9px",
        borderRadius: 7,
        border: selected
          ? `1px solid ${colors.borderHover}`
          : "1px solid transparent",
        background: selected ? colors.raised : "transparent",
        cursor: "pointer",
        textAlign: "left",
      }}
    >
      <span
        style={{
          width: 10,
          height: 10,
          borderRadius: 3,
          background: color,
          flexShrink: 0,
        }}
      />
      <span
        style={{
          flex: 1,
          minWidth: 0,
          overflow: "hidden",
          textOverflow: "ellipsis",
          whiteSpace: "nowrap",
          fontSize: 12,
          fontWeight: 600,
          color: bucket.kind === "none" ? colors.textMuted : colors.text,
        }}
      >
        {bucket.label}
      </span>
      {bucket.kind === "mixed" && (
        <span
          style={{
            padding: "1px 6px",
            borderRadius: 4,
            background: colors.mixedBg,
            color: colors.mixed,
            fontSize: 9,
            fontWeight: 700,
          }}
        >
          MIXED
        </span>
      )}
      <span
        style={{ fontFamily: font.mono, fontSize: 11, color: colors.text }}
      >
        {bucket.count}
      </span>
      <span
        style={{
          width: 44,
          textAlign: "right",
          fontFamily: font.mono,
          fontSize: 11,
          color: colors.textMuted,
        }}
      >
        {sharePercent(bucket.count, total)}
      </span>
    </button>
  );
}

function AnomalyBanner({
  count,
  onView,
}: {
  count: number;
  onView: () => void;
}) {
  return (
    <div
      style={{
        display: "flex",
        alignItems: "center",
        gap: 8,
        padding: "8px 12px",
        border: `1px solid ${colors.mixedBorder}`,
        borderRadius: radii.card,
        background: colors.mixedPanel,
      }}
    >
      <span style={{ color: colors.mixed }}>⚠</span>
      <span style={{ fontSize: 11.5, color: colors.mixedText }}>
        {count} image{count > 1 ? "s" : ""} match more than one group — counted
        in a mixed slice. Review the captions to keep groups exclusive.
      </span>
      <button
        onClick={onView}
        style={{
          border: "none",
          background: "transparent",
          color: colors.mixed,
          fontSize: 11,
          fontWeight: 600,
          cursor: "pointer",
        }}
      >
        View
      </button>
    </div>
  );
}

/**
 * A tile chip carries its *group's* own colour — so a media matching two
 * groups shows both, rather than the violet of the mixed slice it counts in.
 */
function BalanceTile({
  card,
  colorByGroup,
}: {
  card: BalanceCard;
  colorByGroup: Record<string, string>;
}) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
      <div style={{ position: "relative" }}>
        <img
          src={card.thumb}
          alt={card.name}
          style={{
            width: "100%",
            aspectRatio: "1 / 1",
            objectFit: "cover",
            borderRadius: 7,
            border: `1px solid ${colors.borderControl}`,
            display: "block",
          }}
        />
        {card.is_video && (
          <span
            style={{
              position: "absolute",
              top: 4,
              right: 4,
              padding: "1px 5px",
              borderRadius: 4,
              background: "rgba(10,11,13,0.7)",
              color: colors.textSecondary,
              fontFamily: font.mono,
              fontSize: 8.5,
              fontWeight: 700,
            }}
          >
            VID
          </span>
        )}
      </div>
      <span
        style={{
          overflow: "hidden",
          textOverflow: "ellipsis",
          whiteSpace: "nowrap",
          fontFamily: font.mono,
          fontSize: 10,
          color: colors.textMuted,
        }}
      >
        {card.name}
      </span>
      <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
        {card.groups.length === 0 ? (
          <span style={{ ...tileChip, color: colors.textFaint }}>no match</span>
        ) : (
          card.groups.map((chip) => (
            <span
              key={chip.group_id}
              style={{
                ...tileChip,
                color: colorByGroup[chip.group_id] ?? colors.textFaint,
              }}
            >
              {chip.label || "untitled"}
            </span>
          ))
        )}
      </div>
    </div>
  );
}

function Empty({ text }: { text: string }) {
  return (
    <div
      style={{
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        flex: 1,
        padding: 40,
        color: colors.textFaint,
        fontSize: 13,
      }}
    >
      ◌ {text}
    </div>
  );
}

const pagerButton = {
  width: 26,
  height: 26,
  borderRadius: 6,
  border: `1px solid ${colors.borderControl}`,
  background: colors.raised,
  color: colors.text,
  cursor: "pointer",
} as const;

const tileChip = {
  padding: "1px 6px",
  borderRadius: 4,
  border: `1px solid ${colors.borderControl}`,
  background: colors.card,
  fontSize: 9,
  fontWeight: 600,
} as const;
