/**
 * The Balance view: how a dataset's media spread across a tree of families,
 * and how often each one is shown to the trainer.
 *
 * Matching is on **tags** — a family word counts when the media carries
 * exactly that tag. The left rail holds the tree; the sunburst draws one ring
 * per depth, each family inside its parent's arc, because a sub-family is an
 * intersection of its parent.
 *
 * What the tab really doses is **exposure**: every media carries a repeat
 * count solved from the targets, and a family's exposure is the sum of the
 * repeats behind it. A family short of its target is simply shown more often,
 * which is what a deploy then materialises — so the legend reads in points of
 * exposure, the tiles carry their ×N, and a media the solver dropped shows
 * ×0 and is skipped on the way out.
 *
 * Everything is live: an edited tag re-counts and re-solves the tree without
 * a refresh, because those mutations drop these queries.
 */

import { useEffect, useMemo, useState } from "react";
import {
  useBalanceDistribution,
  useBalanceGrid,
  useBalanceTree,
  useDatasets,
} from "../../api/hooks";
import { api } from "../../api/client";
import type { BalanceCard, BalanceRepeated } from "../../api/types";
import { Toggle } from "../atoms";
import { colors, font } from "../../design/tokens";
import {
  buildRows,
  DETACHED_MARK,
  flattenTree,
  NO_MATCH_COLOR,
  NO_MATCH_KEY,
  share,
  sunburstSlices,
} from "../../lib/balance";
import type { BalanceTreeRow } from "../../lib/balance";
import type { SelectedTag } from "../molecules/TagFilter";
import { BalanceSunburst } from "../molecules/BalanceSunburst";
import { BalanceGroupsPanel } from "./BalanceGroupsPanel";
import { DatasetComposerModal } from "./DatasetComposerModal";
import { MediaDetailPanel } from "./MediaDetailPanel";
import { useUiStore } from "../../store/uiStore";

const PAGE_SIZE = 40;

/** What "Find images" opens the library picker on. */
interface FindTarget {
  title: string;
  tags: SelectedTag[];
}

export function BalanceView() {
  const datasetId = useUiStore((state) => state.datasetId);
  const qualityMetric = useUiStore((state) => state.qualityMetric);
  const sel = useUiStore((state) => state.tagBalanceView.sel);
  const page = useUiStore((state) => state.tagBalanceView.page);
  const setBalanceView = useUiStore((state) => state.setTagBalanceView);
  // Clicking a tile focuses it in the workspace's own detail panel — the
  // point of the tab is to spot an off-balance media and go fix it.
  const focusKey = useUiStore((state) => state.datasetsView.focusKey);
  const setDatasetsView = useUiStore((state) => state.setDatasetsView);
  const setFocus = (key: string | null) => setDatasetsView({ focusKey: key });
  const datasets = useDatasets();
  const datasetName =
    datasets.data?.datasets.find((dataset) => dataset.id === datasetId)?.name ??
    "";
  const [includeHidden, setIncludeHidden] = useState(false);
  const [find, setFind] = useState<FindTarget | null>(null);
  // Hovering is a pointer, not a filter: it cross-highlights the slice and
  // its legend row (and feeds the centre readout) without selecting.
  const [hovered, setHovered] = useState<string | null>(null);

  const tree = useBalanceTree(datasetId);
  const distribution = useBalanceDistribution(datasetId, includeHidden);
  const grid = useBalanceGrid(
    {
      dataset_id: datasetId ?? 0,
      node: sel ?? "",
      include_hidden: includeHidden,
      offset: (page - 1) * PAGE_SIZE,
      limit: PAGE_SIZE,
      quality_metric: qualityMetric,
    },
    datasetId != null,
  );

  const data = distribution.data;
  const nodes = useMemo(() => data?.nodes ?? [], [data]);
  const { roots, byId } = useMemo(() => buildRows(nodes), [nodes]);
  const maxDepth = useMemo(
    () => nodes.reduce((deep, node) => Math.max(deep, node.depth), 1),
    [nodes],
  );
  const slices = useMemo(
    () =>
      sunburstSlices(
        roots,
        data?.exposure ?? 0,
        maxDepth,
        data?.no_match ?? 0,
      ),
    [roots, data, maxDepth],
  );

  // A selection names a family: removing that family must not leave an empty
  // grid behind.
  useEffect(() => {
    if (!sel || !data || sel === NO_MATCH_KEY) return;
    if (!nodes.some((node) => node.id === sel)) setBalanceView({ sel: null });
  }, [sel, data, nodes, setBalanceView]);

  if (datasetId == null) {
    return <Empty text="Select a dataset to start." />;
  }

  const total = grid.data?.total ?? 0;
  const pageCount = Math.max(1, Math.ceil(total / PAGE_SIZE));
  const selected = sel ? byId.get(sel) : undefined;
  const toggle = (key: string) =>
    setBalanceView({ sel: sel === key ? null : key });

  // A family's picker is seeded with what it really matches on: its own words
  // plus, when it inherits, its parent's — the pair that describes the media
  // that would land in it.
  const openFind = async (row: BalanceTreeRow) => {
    const flat = flattenTree(tree.data?.tree ?? []);
    const own = flat.find((entry) => entry.node.id === row.id)?.node;
    const parent = row.detached
      ? undefined
      : flat.find((entry) => entry.node.id === row.parent_id)?.node;
    const words = [...(parent?.words ?? []), ...(own?.words ?? [])];
    setFind({ title: row.path.join(" / "), tags: await resolveTags(words) });
  };

  const openFindFor = async (media: BalanceRepeated) => {
    setFind({
      title: media.name,
      tags: await resolveTags(media.words),
    });
  };

  return (
    <div style={{ display: "flex", flex: 1, minHeight: 0 }}>
      <BalanceGroupsPanel
        datasetId={datasetId}
        distribution={data}
        tree={tree.data?.tree ?? []}
        rows={byId}
        selected={sel}
        hovered={hovered}
        onSelect={toggle}
        onHover={setHovered}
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
        <div style={{ display: "flex", flexWrap: "wrap", gap: 26 }}>
          <BalanceSunburst
            slices={slices}
            total={data?.exposure ?? 0}
            selected={sel}
            hovered={hovered}
            onSelect={toggle}
            onHover={setHovered}
          />
          <Legend
            roots={roots}
            exposure={data?.exposure ?? 0}
            noMatch={data?.no_match ?? 0}
            tolerance={data?.tolerance ?? 1}
            selected={sel}
            hovered={hovered}
            onSelect={toggle}
            onHover={setHovered}
            onFind={openFind}
          />
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <span style={{ fontSize: 12, fontWeight: 700, color: colors.text }}>
            {sel === NO_MATCH_KEY
              ? `No match — ${total} media`
              : selected
                ? `${selected.path.join(" / ")} — ${total} media`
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
            Live — counts follow tag edits
          </span>
        </div>

        {(data?.most_repeated?.length ?? 0) > 0 && (
          <MostRepeated
            rows={data?.most_repeated ?? []}
            colorOf={(nodeId) => byId.get(nodeId)?.color ?? colors.textFaint}
            onFind={openFindFor}
          />
        )}

        {total === 0 ? (
          <Empty text="No media in this family." />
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
                rows={byId}
                focused={focusKey === card.key}
                onFocus={() =>
                  setFocus(focusKey === card.key ? null : card.key)
                }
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

      <MediaDetailPanel
        focusKey={focusKey}
        onClose={() => setFocus(null)}
        datasetId={datasetId}
        datasetName={datasetName}
        onFocusChange={setFocus}
      />

      {/* "Find images" reuses the real library picker rather than a second
          one: the family's words only *seed* its tag filter. */}
      {find && (
        <DatasetComposerModal
          datasetId={datasetId}
          datasetName={`${datasetName} · ${find.title}`}
          seedInclude={find.tags}
          seedMatch="any"
          onClose={() => setFind(null)}
        />
      )}
    </div>
  );
}

/**
 * Turn a family's words into library tags.
 *
 * A word names a tag, but nothing guarantees the tag exists: only the ones
 * that resolve can seed the picker's filter; the rest are dropped rather
 * than silently filtering everything out.
 */
async function resolveTags(words: string[]): Promise<SelectedTag[]> {
  const found: SelectedTag[] = [];
  for (const word of words) {
    const hit = await api
      .get<{ tags: { id: number; name: string }[] }>("/tags/search", {
        query: word,
      })
      .then((data) =>
        data.tags.find(
          (tag) => tag.name.toLowerCase() === word.trim().toLowerCase(),
        ),
      )
      .catch(() => undefined);
    if (hit) found.push({ id: hit.id, name: hit.name });
  }
  return found;
}

/**
 * The legend, walked depth-first like the sunburst is drawn.
 *
 * Every column reads in exposure, so a row says what training sees of the
 * family rather than how many files sit behind it — the two only agree when
 * nothing is repeated.
 */
function Legend({
  roots,
  exposure,
  noMatch,
  tolerance,
  selected,
  hovered,
  onSelect,
  onHover,
  onFind,
}: {
  roots: BalanceTreeRow[];
  exposure: number;
  noMatch: number;
  tolerance: number;
  selected: string | null;
  hovered: string | null;
  onSelect: (key: string) => void;
  onHover: (key: string | null) => void;
  onFind: (row: BalanceTreeRow) => void;
}) {
  const rendered: React.ReactNode[] = [];
  const walk = (rows: BalanceTreeRow[]) => {
    for (const row of rows) {
      rendered.push(
        <LegendRow
          key={row.id}
          rowKey={row.id}
          depth={row.depth}
          color={row.color}
          label={row.label}
          count={row.count}
          exposure={row.exposure}
          parentExposure={row.parent_exposure}
          parentLabel={row.parent_label ?? "dataset"}
          total={exposure}
          deviation={row.deviation}
          within={row.within_tolerance}
          tolerance={tolerance}
          detached={row.detached}
          childrenSum={row.children_sum}
          selected={selected === row.id}
          hovered={hovered === row.id}
          onSelect={() => onSelect(row.id)}
          onHover={onHover}
          onFind={() => onFind(row)}
        />,
      );
      walk(row.children);
    }
  };
  walk(roots);
  return (
    <div
      style={{ flex: 1, minWidth: 530, maxWidth: 610 }}
      onMouseLeave={() => onHover(null)}
    >
      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: 8,
          padding: "0 9px 4px",
          fontSize: 9,
          letterSpacing: "0.06em",
          textTransform: "uppercase",
          whiteSpace: "nowrap",
          color: colors.textFaint,
        }}
      >
        <span style={{ width: 10 }} />
        <span style={{ flex: 1, minWidth: 78 }}>Family</span>
        <span>n</span>
        <span style={{ width: SHARE_WIDTH, textAlign: "right" }}>exposure</span>
        <span style={{ width: 40, textAlign: "right" }}>% data</span>
        <span style={{ width: 74, textAlign: "right" }}>vs target</span>
        <span style={{ width: FIND_WIDTH }} />
      </div>
      {roots.length === 0 && (
        <span
          style={{ fontSize: 11.5, color: colors.textFaint, paddingLeft: 9 }}
        >
          Add a family to see the distribution.
        </span>
      )}
      {rendered}
      {exposure > 0 && (
        <LegendRow
          rowKey={NO_MATCH_KEY}
          depth={1}
          color={NO_MATCH_COLOR}
          label="no match"
          muted
          count={noMatch}
          exposure={noMatch}
          parentExposure={exposure}
          parentLabel="train set"
          total={exposure}
          deviation={null}
          within={false}
          tolerance={tolerance}
          detached={false}
          childrenSum={null}
          selected={selected === NO_MATCH_KEY}
          hovered={hovered === NO_MATCH_KEY}
          onSelect={() => onSelect(NO_MATCH_KEY)}
          onHover={onHover}
        />
      )}
    </div>
  );
}

/** One legend line — a family, or the "no match" rest. */
function LegendRow({
  rowKey,
  depth,
  color,
  label,
  muted = false,
  count,
  exposure,
  parentExposure,
  parentLabel,
  total,
  deviation,
  within,
  tolerance,
  detached,
  childrenSum,
  selected,
  hovered,
  onSelect,
  onHover,
  onFind,
}: {
  rowKey: string;
  depth: number;
  color: string;
  label: string;
  /** Greys the label: a rest row is a leftover, not a family. */
  muted?: boolean;
  count: number;
  exposure: number;
  parentExposure: number;
  parentLabel: string;
  total: number;
  deviation: number | null;
  within: boolean;
  tolerance: number;
  detached: boolean;
  childrenSum: number | null;
  selected: boolean;
  hovered: boolean;
  onSelect: () => void;
  onHover: (key: string | null) => void;
  /** Absent on the rows that are not a family: nothing to go find. */
  onFind?: () => void;
}) {
  // Under target is the actionable one — it is the only state that offers a
  // way out (go find images); over target is merely worth knowing.
  const deficit = deviation != null && deviation < -tolerance;
  const pct = parentExposure ? (exposure / parentExposure) * 100 : 0;
  return (
    <div
      onClick={onSelect}
      onMouseEnter={() => onHover(rowKey)}
      style={{
        ...legendRow,
        paddingLeft: 9 + (depth - 1) * 16,
        background: selected
          ? colors.raised
          : hovered
            ? colors.card
            : "transparent",
        border: `1px solid ${
          selected
            ? colors.borderHover
            : hovered
              ? colors.borderControl
              : "transparent"
        }`,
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
          ...legendLabel,
          color: muted ? colors.textMuted : colors.text,
        }}
      >
        {label}
      </span>
      {detached && (
        <span
          title="Detached — counts on the whole dataset, not inside its parent"
          style={{ flexShrink: 0, fontSize: 9, color: colors.warn }}
        >
          {DETACHED_MARK}
        </span>
      )}
      {childrenSum != null && (
        <span
          title={`Sub-family exposures sum to ${childrenSum}% of this family — an image matching several sub-families counts fully in each, which is how training sees it`}
          style={{
            flexShrink: 0,
            fontFamily: font.mono,
            fontSize: 9,
            color: colors.mixed,
            cursor: "help",
          }}
        >
          Σ{childrenSum}%
        </span>
      )}
      <span style={{ fontFamily: font.mono, fontSize: 11, color: colors.text }}>
        {count}
      </span>
      <span
        style={{
          width: SHARE_WIDTH,
          display: "flex",
          alignItems: "center",
          gap: 6,
        }}
      >
        <span
          style={{
            width: 40,
            height: 5,
            borderRadius: 3,
            background: colors.border,
            flexShrink: 0,
            overflow: "hidden",
          }}
        >
          <span
            style={{
              display: "block",
              width: `${Math.min(100, pct)}%`,
              height: "100%",
              background: color,
            }}
          />
        </span>
        <span
          style={{
            width: 34,
            textAlign: "right",
            fontFamily: font.mono,
            fontSize: 10.5,
            color: colors.textSecondaryAlt,
          }}
        >
          {share(exposure, parentExposure)}
        </span>
        <span
          style={{
            flex: 1,
            minWidth: 0,
            overflow: "hidden",
            textOverflow: "ellipsis",
            whiteSpace: "nowrap",
            fontSize: 9.5,
            color: colors.textFaint,
          }}
        >
          of {parentLabel}
        </span>
      </span>
      <span
        style={{
          width: 40,
          textAlign: "right",
          fontFamily: font.mono,
          fontSize: 10.5,
          color: colors.textFaint,
        }}
      >
        {share(exposure, total)}
      </span>
      <span
        style={{
          width: 74,
          textAlign: "right",
          fontFamily: font.mono,
          fontSize: 10,
          color:
            deviation == null
              ? colors.textFaint
              : within
                ? colors.ok
                : deviation < 0
                  ? colors.accent
                  : colors.warn,
        }}
      >
        {deviation == null
          ? "—"
          : `${within ? "✓ " : ""}${deviation >= 0 ? "+" : ""}${deviation.toFixed(1)}pt`}
      </span>
      <span style={{ width: FIND_WIDTH, textAlign: "right" }}>
        {deficit && onFind && (
          <button
            title="Open the media picker with these tags pre-filled"
            onClick={(event) => {
              event.stopPropagation();
              onFind();
            }}
            style={findPill}
          >
            FIND
          </button>
        )}
      </span>
    </div>
  );
}

/**
 * The media the solver leans on hardest.
 *
 * A high repeat count is a symptom, not a fix: the dataset is thin on that
 * combination, and showing one image eight times teaches the model that one
 * image. The row therefore ends on a FIND that opens the library on the
 * exact combination, so the answer can be real images instead.
 */
function MostRepeated({
  rows,
  colorOf,
  onFind,
}: {
  rows: BalanceRepeated[];
  colorOf: (nodeId: string) => string;
  onFind: (media: BalanceRepeated) => void;
}) {
  const top = rows[0]?.repeats ?? 1;
  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        gap: 7,
        padding: "10px 12px",
        border: `1px solid ${colors.borderControl}`,
        borderRadius: 9,
        background: colors.app,
      }}
    >
      <div style={{ display: "flex", alignItems: "baseline", gap: 8 }}>
        <span
          style={{
            fontSize: 10,
            fontWeight: 600,
            letterSpacing: "0.08em",
            textTransform: "uppercase",
            color: colors.textMuted,
          }}
        >
          Most repeated
        </span>
        <span style={{ fontSize: 10, color: colors.textFaint }}>
          high repeats = the dataset is thin there — add real images instead
        </span>
      </div>
      {rows.map((row) => (
        <div
          key={row.key}
          style={{ display: "flex", alignItems: "center", gap: 8 }}
        >
          <img
            src={row.thumb}
            alt={row.name}
            style={{
              width: 26,
              height: 26,
              borderRadius: 5,
              objectFit: "cover",
              border: `1px solid ${colors.borderControl}`,
              flexShrink: 0,
            }}
          />
          <span
            style={{
              width: 34,
              flexShrink: 0,
              fontFamily: font.mono,
              fontSize: 11,
              fontWeight: 700,
              color: row.hot ? colors.danger : colors.mixed,
            }}
          >
            ×{row.repeats}
          </span>
          <span
            style={{
              width: 120,
              height: 5,
              borderRadius: 3,
              background: colors.border,
              overflow: "hidden",
              flexShrink: 0,
            }}
          >
            <span
              style={{
                display: "block",
                height: "100%",
                width: `${Math.round((row.repeats / top) * 100)}%`,
                background: row.hot ? colors.danger : colors.mixed,
              }}
            />
          </span>
          <span
            style={{
              overflow: "hidden",
              textOverflow: "ellipsis",
              whiteSpace: "nowrap",
              fontFamily: font.mono,
              fontSize: 10.5,
              color: colors.textMuted,
            }}
          >
            {row.name}
          </span>
          <span
            style={{
              flex: 1,
              minWidth: 0,
              display: "flex",
              gap: 4,
              overflow: "hidden",
            }}
          >
            {row.families.map((family) => (
              <span
                key={family.node_id}
                style={{ ...tileChip, color: colorOf(family.node_id) }}
              >
                {family.label || "family"}
              </span>
            ))}
          </span>
          <button
            title="Open the media picker pre-filled with this combination — add real images to lower the repeats"
            onClick={() => onFind(row)}
            style={findPill}
          >
            FIND
          </button>
        </div>
      ))}
    </div>
  );
}

/**
 * A tile chip carries its *family's* own colour, deepest family first — a
 * media of "woman / portrait" reads better as "portrait". The ×N badge says
 * what the deploy will write of it; ×0 is the solver's way of leaving a
 * media out, so the tile dims rather than disappears.
 */
function BalanceTile({
  card,
  rows,
  focused,
  onFocus,
}: {
  card: BalanceCard;
  rows: Map<string, BalanceTreeRow>;
  focused: boolean;
  onFocus: () => void;
}) {
  const excluded = card.repeats === 0;
  return (
    <div
      onClick={onFocus}
      style={{
        display: "flex",
        flexDirection: "column",
        gap: 5,
        cursor: "pointer",
      }}
    >
      <div style={{ position: "relative" }}>
        <img
          src={card.thumb}
          alt={card.name}
          style={{
            width: "100%",
            aspectRatio: "1 / 1",
            objectFit: "cover",
            borderRadius: 7,
            border: `1px solid ${
              focused ? colors.accent : colors.borderControl
            }`,
            outline: focused ? `1px solid ${colors.accent}` : "none",
            opacity: excluded ? 0.35 : 1,
            display: "block",
          }}
        />
        {card.repeats !== 1 && (
          <span
            title={
              excluded
                ? "Excluded by the balancer — the deploy skips this media"
                : `The deploy writes ${card.repeats} copies with the same caption`
            }
            style={{
              position: "absolute",
              top: 4,
              left: 4,
              padding: "1px 5px",
              borderRadius: 4,
              background: excluded ? colors.dangerBg : colors.mixedPanel,
              color: excluded ? colors.danger : colors.mixed,
              fontFamily: font.mono,
              fontSize: 8.5,
              fontWeight: 700,
            }}
          >
            ×{card.repeats}
          </span>
        )}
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
              key={chip.node_id}
              style={{
                ...tileChip,
                color: rows.get(chip.node_id)?.color ?? colors.textFaint,
              }}
            >
              {chip.label || "family"}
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

const legendRow = {
  display: "flex",
  alignItems: "center",
  gap: 8,
  padding: "6px 9px",
  borderRadius: 7,
  cursor: "pointer",
} as const;

const legendLabel = {
  flex: 1,
  minWidth: 0,
  overflow: "hidden",
  textOverflow: "ellipsis",
  whiteSpace: "nowrap",
  fontSize: 12,
  fontWeight: 600,
  color: colors.text,
} as const;

/** The exposure block: mini bar + % + "of {parent}", fixed so the numbers of
 *  every row line up whatever the nesting. */
const SHARE_WIDTH = 148;

/** The FIND column, kept even on rows without one so the grid stays square. */
const FIND_WIDTH = 44;

const findPill = {
  flexShrink: 0,
  padding: "2px 7px",
  borderRadius: 5,
  border: `1px solid ${colors.accentBorder}`,
  background: colors.accentTintAlt,
  color: colors.accent,
  fontSize: 9,
  fontWeight: 700,
  cursor: "pointer",
} as const;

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
  flexShrink: 0,
  padding: "1px 6px",
  borderRadius: 4,
  border: `1px solid ${colors.borderControl}`,
  background: colors.card,
  fontSize: 9,
  fontWeight: 600,
} as const;
