/**
 * Caption versions — the full-screen "⑂ Versions" screen of the Caption tab.
 *
 * Makes the revision model directly manipulable: the left column lists the
 * media of the current grid page with the state of their history, the centre
 * draws the focused media's version tree (trunk numbered r1…rn, sub-trees
 * indented under their parent), and the right column acts on the picked
 * version — move the shared head, freeze this dataset, start a sub-tree,
 * name it, or drop it. Check two media or more and the centre switches to
 * the bulk panel, which runs the same operations over the whole selection.
 *
 * Everything is scoped to one dataset and one caption type: the header names
 * both, and no action ever moves what another dataset points at.
 */

import { useEffect, useMemo, useRef, useState } from "react";
import {
  useBranchVersion,
  useCaptionGrid,
  useCaptionTypes,
  useDatasets,
  useDeleteVersion,
  useSetVersionAlias,
  useSetVersionHead,
  useSetVersionPin,
  useVersionBulk,
  useVersionOverview,
  useVersionTree,
} from "../../api/hooks";
import type { GridParams } from "../../api/hooks";
import type { CaptionCard, VersionNode, VersionRow } from "../../api/types";
import { colors, font, radii, versionSource } from "../../design/tokens";
import { versionStateColor } from "../../design/tokens";
import { Segmented } from "../atoms";
import { useUiStore } from "../../store/uiStore";

const PAGE_SIZE = 40;
const TOAST_MS = 2600;
/** Indent of one sub-tree level, and the width of a card's rail column. */
const RAIL = 26;

export function CaptionVersionsOverlay() {
  const open = useUiStore((state) => state.captionVersions.open);
  if (!open) return null;
  return <VersionsScreen />;
}

function VersionsScreen() {
  const focusFromStore = useUiStore((state) => state.captionVersions.focusKey);
  const close = useUiStore((state) => state.closeCaptionVersions);
  const datasetId = useUiStore((state) => state.datasetId);
  const gridType = useUiStore((state) => state.captionType);
  const reviewFilter = useUiStore((state) => state.reviewFilter);
  const qualityMetric = useUiStore((state) => state.qualityMetric);
  const search = useUiStore((state) => state.captionSearch);
  const searchIgnoreCase = useUiStore(
    (state) => state.captionSearchIgnoreCase,
  );
  const sort = useUiStore((state) => state.captionSort);
  const page = useUiStore((state) => state.page);

  const datasets = useDatasets();
  const types = useCaptionTypes();
  // The virtual tags type mirrors the media's tags: no revision, nothing to
  // version — it never appears in this screen's switch.
  const typeOptions = (types.data?.types ?? [])
    .filter((type) => type !== "tags")
    .map((type) => ({ value: type, label: `.${type}` }));
  const [captionType, setCaptionType] = useState(
    gridType === "tags" ? "" : gridType,
  );
  useEffect(() => {
    if (!captionType && typeOptions.length) {
      setCaptionType(typeOptions[0].value);
    }
  }, [captionType, typeOptions]);

  // The very page the grid shows, resolved with the same filters: the
  // overlay versions what the user is looking at, not the whole dataset.
  const gridParams: GridParams = {
    dataset_id: datasetId ?? 0,
    caption_type: captionType || gridType,
    review_filter: reviewFilter,
    offset: (page - 1) * PAGE_SIZE,
    limit: PAGE_SIZE,
    quality_metric: qualityMetric,
    search,
    search_ignore_case: searchIgnoreCase,
    sort,
  };
  const grid = useCaptionGrid(gridParams, datasetId != null);
  const cards = useMemo(() => grid.data?.items ?? [], [grid.data]);
  const keys = useMemo(() => cards.map((card) => card.key), [cards]);

  const [checked, setChecked] = useState<Set<string>>(new Set());
  const [focusKey, setFocusKey] = useState<string | null>(focusFromStore);
  const [nodeId, setNodeId] = useState<number | null>(null);
  const [compare, setCompare] = useState(false);
  const [label, setLabel] = useState("");
  const [aliasEdit, setAliasEdit] = useState(false);
  const [aliasDraft, setAliasDraft] = useState("");
  const [toast, setToast] = useState("");
  const toastTimer = useRef<number | null>(null);

  const notify = (message: string) => {
    if (toastTimer.current) window.clearTimeout(toastTimer.current);
    setToast(message);
    toastTimer.current = window.setTimeout(() => setToast(""), TOAST_MS);
  };
  useEffect(
    () => () => {
      if (toastTimer.current) window.clearTimeout(toastTimer.current);
    },
    [],
  );

  // The stored focus may not be on this page (or the page may have changed
  // under the overlay): fall back to the first card.
  useEffect(() => {
    if (keys.length && (!focusKey || !keys.includes(focusKey))) {
      setFocusKey(keys[0]);
    }
  }, [keys, focusKey]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") close();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [close]);

  const overview = useVersionOverview(
    datasetId,
    captionType,
    keys,
    !!captionType,
  );
  const rows = useMemo(() => {
    const byKey = new Map<string, VersionRow>();
    (overview.data?.items ?? []).forEach((row) => byKey.set(row.key, row));
    return byKey;
  }, [overview.data]);

  const bulk = checked.size > 1;
  const tree = useVersionTree(datasetId, captionType, focusKey, !bulk);
  const nodes = tree.data?.nodes ?? [];
  const selected =
    nodes.find((node) => node.id === nodeId) ??
    nodes.find((node) => node.is_effective) ??
    nodes[0] ??
    null;

  // Picking another media or another type invalidates what the right column
  // was editing.
  useEffect(() => {
    setNodeId(null);
    setCompare(false);
    setAliasEdit(false);
    setAliasDraft("");
  }, [focusKey, captionType]);

  const datasetName =
    datasets.data?.datasets.find((dataset) => dataset.id === datasetId)
      ?.name ?? "";
  const focusCard = cards.find((card) => card.key === focusKey) ?? null;

  const focusRow = (key: string) => {
    setFocusKey(key);
    setNodeId(null);
    setCompare(false);
  };
  const toggleRow = (key: string) => {
    setChecked((previous) => {
      const next = new Set(previous);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
    setFocusKey(key);
    setNodeId(null);
  };

  return (
    <div style={overlayStyle}>
      <div style={headerStyle}>
        <span style={{ fontSize: 14, fontWeight: 700, color: colors.text }}>
          ⑂ Caption versions
        </span>
        <span
          style={{ fontFamily: font.mono, fontSize: 11, color: colors.mixed }}
        >
          {datasetName}
        </span>
        {typeOptions.length > 0 && (
          <Segmented
            value={captionType}
            onChange={setCaptionType}
            options={typeOptions}
          />
        )}
        <span style={{ flex: 1 }} />
        <Legend />
        <button
          type="button"
          onClick={close}
          style={closeButtonStyle}
          title="Close the versions screen (Esc)"
        >
          ✕ Close
        </button>
      </div>

      <div style={{ flex: 1, minHeight: 0, display: "flex" }}>
        <MediaColumn
          cards={cards}
          rows={rows}
          checked={checked}
          focusKey={bulk ? null : focusKey}
          onFocus={focusRow}
          onToggle={toggleRow}
          onCheckAll={() => setChecked(new Set(keys))}
          onCheckNone={() => setChecked(new Set())}
          onCheckPinned={() =>
            setChecked(
              new Set(keys.filter((key) => rows.get(key)?.pinned)),
            )
          }
        />

        {bulk ? (
          <BulkPanel
            datasetId={datasetId ?? 0}
            datasetName={datasetName}
            captionType={captionType}
            keys={[...checked]}
            rows={rows}
            label={label}
            onLabel={setLabel}
            notify={notify}
          />
        ) : (
          <>
            <TreeColumn
              card={focusCard}
              captionType={captionType}
              datasetName={datasetName}
              versions={tree.data?.versions ?? 0}
              effectiveLabel={tree.data?.effective_label ?? ""}
              pinned={tree.data?.pinned ?? false}
              nodes={nodes}
              selectedId={selected?.id ?? null}
              onPick={(id) => {
                setNodeId(id);
                setAliasEdit(false);
                setAliasDraft("");
              }}
            />
            {selected && (
              <DetailColumn
                node={selected}
                headText={tree.data?.head_text ?? ""}
                datasetId={datasetId ?? 0}
                datasetName={datasetName}
                captionType={captionType}
                mediaKey={focusKey ?? ""}
                mediaName={focusCard?.name ?? ""}
                compare={compare}
                onCompare={setCompare}
                aliasEdit={aliasEdit}
                aliasDraft={aliasDraft}
                onAliasEdit={setAliasEdit}
                onAliasDraft={setAliasDraft}
                onDeleted={() => setNodeId(null)}
                notify={notify}
              />
            )}
          </>
        )}
      </div>

      {toast && <div style={toastStyle}>{toast}</div>}
    </div>
  );
}

function Legend() {
  return (
    <div
      style={{
        display: "flex",
        gap: 12,
        fontSize: 10,
        fontFamily: font.mono,
        color: colors.textMuted,
      }}
    >
      <span>
        <span style={{ color: colors.ok }}>●</span> follows head
      </span>
      <span>
        <span style={{ color: colors.warn }}>●</span> pinned
      </span>
      <span>
        <span style={{ color: colors.mixed }}>●</span> sub-tree
      </span>
      <span>
        <span style={{ color: colors.textFaint }}>○</span> no versions
      </span>
    </div>
  );
}

function MediaColumn({
  cards,
  rows,
  checked,
  focusKey,
  onFocus,
  onToggle,
  onCheckAll,
  onCheckNone,
  onCheckPinned,
}: {
  cards: CaptionCard[];
  rows: Map<string, VersionRow>;
  checked: Set<string>;
  focusKey: string | null;
  onFocus: (key: string) => void;
  onToggle: (key: string) => void;
  onCheckAll: () => void;
  onCheckNone: () => void;
  onCheckPinned: () => void;
}) {
  return (
    <div style={mediaColumnStyle}>
      <div style={mediaHeaderStyle}>
        <span
          style={{
            fontSize: 10,
            letterSpacing: "0.08em",
            textTransform: "uppercase",
            color: colors.textMuted,
            fontWeight: 600,
          }}
        >
          Select
        </span>
        <LinkAction onClick={onCheckAll}>all</LinkAction>
        <LinkAction onClick={onCheckNone}>none</LinkAction>
        <LinkAction onClick={onCheckPinned}>pinned</LinkAction>
        <span style={{ flex: 1 }} />
        <span
          style={{ fontSize: 10, fontFamily: font.mono, color: colors.textMuted }}
        >
          {checked.size}/{cards.length}
        </span>
      </div>

      <div style={{ flex: 1, overflowY: "auto", padding: 6 }}>
        {cards.map((card) => (
          <MediaRow
            key={card.key}
            card={card}
            row={rows.get(card.key)}
            checked={checked.has(card.key)}
            focused={focusKey === card.key}
            onFocus={() => onFocus(card.key)}
            onToggle={() => onToggle(card.key)}
          />
        ))}
      </div>

      <div
        style={{
          flex: "none",
          padding: "8px 12px",
          borderTop: `1px solid ${colors.border}`,
          fontSize: 10,
          color: colors.textFaint,
          lineHeight: 1.5,
        }}
      >
        Click a row to inspect its tree. Check 2+ media — or{" "}
        <span style={{ color: colors.textMuted }}>all</span> — for bulk
        versioning.
      </div>
    </div>
  );
}

function MediaRow({
  card,
  row,
  checked,
  focused,
  onFocus,
  onToggle,
}: {
  card: CaptionCard;
  row: VersionRow | undefined;
  checked: boolean;
  focused: boolean;
  onFocus: () => void;
  onToggle: () => void;
}) {
  const state = row?.state ?? "none";
  const versions = row?.versions ?? 0;
  const sub = !versions
    ? "no caption"
    : `${versions} versions · ${
        row?.pinned
          ? `pinned ${row.effective_label}`
          : `head ${row?.head_label ?? ""}`
      }`;
  return (
    <div
      onClick={onFocus}
      style={{
        display: "flex",
        alignItems: "center",
        gap: 8,
        padding: "5px 7px",
        borderRadius: 7,
        cursor: "pointer",
        marginBottom: 3,
        background: focused ? colors.card : "transparent",
        border: `1px solid ${focused ? colors.borderControl : "transparent"}`,
      }}
    >
      <input
        type="checkbox"
        checked={checked}
        onClick={(event) => event.stopPropagation()}
        onChange={onToggle}
        style={{ flex: "none", accentColor: colors.accent }}
      />
      <img
        src={card.thumb}
        alt=""
        style={{
          width: 30,
          height: 30,
          flex: "none",
          borderRadius: 5,
          objectFit: "cover",
          background: colors.app,
        }}
      />
      <div style={{ flex: 1, minWidth: 0 }}>
        <div
          style={{
            fontSize: 11,
            fontFamily: font.mono,
            color: colors.textSecondary,
            whiteSpace: "nowrap",
            overflow: "hidden",
            textOverflow: "ellipsis",
          }}
        >
          {card.name}
        </div>
        <div
          style={{
            fontSize: 9.5,
            fontFamily: font.mono,
            color: colors.textFaint,
          }}
        >
          {sub}
        </div>
      </div>
      <span
        title={stateTooltip(row)}
        style={{ flex: "none", fontSize: 11, color: versionStateColor(state) }}
      >
        {versions ? "●" : "○"}
      </span>
    </div>
  );
}

function stateTooltip(row: VersionRow | undefined): string {
  if (!row || !row.versions) return "No caption yet";
  if (row.state === "branch") {
    return `Pinned on a sub-tree (${row.effective_label})`;
  }
  if (row.state === "pinned") {
    return `Pinned at ${row.effective_label} — the head can move on`;
  }
  return "Follows the shared head";
}

function TreeColumn({
  card,
  captionType,
  datasetName,
  versions,
  effectiveLabel,
  pinned,
  nodes,
  selectedId,
  onPick,
}: {
  card: CaptionCard | null;
  captionType: string;
  datasetName: string;
  versions: number;
  effectiveLabel: string;
  pinned: boolean;
  nodes: VersionNode[];
  selectedId: number | null;
  onPick: (id: number) => void;
}) {
  const sub = versions
    ? `.${captionType} · ${versions} versions · ${datasetName} shows ` +
      `${effectiveLabel || "—"} (${pinned ? "pinned" : "follows head"})`
    : `.${captionType} · no versions yet`;
  return (
    <div style={{ flex: 1, minWidth: 0, overflowY: "auto", padding: "20px 24px" }}>
      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: 11,
          marginBottom: 14,
        }}
      >
        {card && (
          <img
            src={card.thumb}
            alt=""
            style={{
              width: 44,
              height: 44,
              borderRadius: 7,
              objectFit: "cover",
              background: colors.app,
            }}
          />
        )}
        <div style={{ flex: 1, minWidth: 0 }}>
          <div
            style={{
              fontSize: 13.5,
              fontWeight: 700,
              fontFamily: font.mono,
              color: colors.text,
            }}
          >
            {card?.name ?? ""}
          </div>
          <div
            style={{
              fontSize: 10.5,
              fontFamily: font.mono,
              color: colors.textMuted,
            }}
          >
            {sub}
          </div>
        </div>
      </div>

      {nodes.length === 0 ? (
        <div
          style={{
            padding: "40px 0",
            textAlign: "center",
            color: colors.textFaint,
            fontSize: 12,
          }}
        >
          No caption yet — nothing to version.
          <br />
          <span style={{ fontSize: 10.5 }}>
            Generate or type a caption first; every save lands here as r1.
          </span>
        </div>
      ) : (
        <div style={{ display: "flex", flexDirection: "column" }}>
          {nodes.map((node) => (
            <VersionCard
              key={node.id}
              node={node}
              datasetName={datasetName}
              selected={node.id === selectedId}
              onPick={() => onPick(node.id)}
            />
          ))}
        </div>
      )}
    </div>
  );
}

function VersionCard({
  node,
  datasetName,
  selected,
  onPick,
}: {
  node: VersionNode;
  datasetName: string;
  selected: boolean;
  onPick: () => void;
}) {
  const source = versionSource(node.source);
  return (
    <div style={{ display: "flex", marginLeft: node.depth * RAIL }}>
      <div style={{ width: RAIL, flex: "none", position: "relative" }}>
        <div
          style={{
            position: "absolute",
            left: 12,
            top: 0,
            bottom: 0,
            width: 2,
            background: node.depth > 0 ? colors.branchBorder : colors.border,
          }}
        />
        <div
          style={{
            position: "absolute",
            left: 8,
            top: 18,
            width: 10,
            height: 10,
            borderRadius: "50%",
            background: dotColor(node),
            border: `2px solid ${colors.versions}`,
          }}
        />
      </div>
      <div
        onClick={onPick}
        style={{
          flex: 1,
          minWidth: 0,
          cursor: "pointer",
          background: selected ? colors.pickedBg : colors.toolbar,
          border: `1px solid ${selected ? colors.pickedBorder : colors.border}`,
          borderRadius: radii.card,
          padding: "9px 12px",
          margin: "0 0 7px 6px",
        }}
      >
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 8,
            flexWrap: "wrap",
          }}
        >
          <span
            style={{
              fontSize: 11.5,
              fontWeight: 700,
              fontFamily: font.mono,
              color: colors.text,
            }}
          >
            {node.label}
          </span>
          {node.alias && <AliasChip alias={node.alias} />}
          <span style={{ ...badgeStyle, color: source.color }}>
            {source.text}
          </span>
          {node.is_head && (
            <span
              style={{
                ...badgeStyle,
                fontWeight: 700,
                background: colors.okBg,
                borderColor: colors.okBorder,
                color: colors.ok,
              }}
            >
              HEAD
            </span>
          )}
          {node.pins.map((pin) => (
            <span
              key={pin.id}
              style={{
                ...badgeStyle,
                background: colors.pinBg,
                borderColor: colors.warnBorder,
                color: colors.warn,
              }}
            >
              📌 {pin.name}
            </span>
          ))}
          {node.is_effective && (
            <span
              style={{
                fontSize: 9,
                fontFamily: font.mono,
                color: colors.accent,
              }}
            >
              → shown in {datasetName}
            </span>
          )}
          <span style={{ flex: 1 }} />
          <span
            style={{
              fontSize: 9.5,
              fontFamily: font.mono,
              color: colors.textFaint,
            }}
          >
            {sinceLabel(node.created_at)}
          </span>
        </div>

        {node.depth > 0 && (
          <div
            style={{
              fontSize: 9.5,
              fontFamily: font.mono,
              color: colors.mixed,
              marginTop: 3,
            }}
          >
            ↳ branched from {node.parent_label ?? "a deleted version"}
          </div>
        )}

        <div
          style={{
            fontSize: 11,
            color: colors.textMutedAlt,
            lineHeight: 1.45,
            marginTop: 4,
            display: "-webkit-box",
            WebkitLineClamp: 2,
            WebkitBoxOrient: "vertical",
            overflow: "hidden",
          }}
        >
          {node.text}
        </div>

        <div
          style={{
            fontSize: 9.5,
            fontFamily: font.mono,
            color: colors.textFaint,
            marginTop: 4,
          }}
        >
          {node.message || "—"} · {scoreLine(node)}
        </div>
      </div>
    </div>
  );
}

function AliasChip({ alias }: { alias: string }) {
  return (
    <span
      style={{
        ...badgeStyle,
        background: colors.aliasBg,
        borderColor: colors.groundingBorder,
        color: colors.info,
      }}
    >
      ✎ {alias}
    </span>
  );
}

function DetailColumn({
  node,
  headText,
  datasetId,
  datasetName,
  captionType,
  mediaKey,
  mediaName,
  compare,
  onCompare,
  aliasEdit,
  aliasDraft,
  onAliasEdit,
  onAliasDraft,
  onDeleted,
  notify,
}: {
  node: VersionNode;
  headText: string;
  datasetId: number;
  datasetName: string;
  captionType: string;
  mediaKey: string;
  mediaName: string;
  compare: boolean;
  onCompare: (on: boolean) => void;
  aliasEdit: boolean;
  aliasDraft: string;
  onAliasEdit: (on: boolean) => void;
  onAliasDraft: (draft: string) => void;
  onDeleted: () => void;
  notify: (message: string) => void;
}) {
  const setHead = useSetVersionHead();
  const setPin = useSetVersionPin();
  const branch = useBranchVersion();
  const setAlias = useSetVersionAlias();
  const remove = useDeleteVersion();

  const source = versionSource(node.source);
  const pinnedHere = node.pins.some((pin) => pin.id === datasetId);
  const canDelete = !node.is_head && node.pins.length === 0;
  const whyNotDelete = node.is_head
    ? "The head cannot be deleted — make another version the head first."
    : `Pinned by ${node.pins.map((pin) => pin.name).join(", ")} — unpin it first.`;

  const saveAlias = () => {
    const value = aliasDraft.trim();
    setAlias.mutate({ revision_id: node.id, alias: value });
    onAliasEdit(false);
    onAliasDraft("");
    notify(
      value
        ? `${node.label} aliased “${value}”`
        : `Alias removed from ${node.label}`,
    );
  };

  return (
    <div style={detailColumnStyle}>
      <div style={{ display: "flex", alignItems: "baseline", gap: 8 }}>
        <span
          style={{
            fontSize: 15,
            fontWeight: 700,
            fontFamily: font.mono,
            color: colors.text,
          }}
        >
          {node.label}
        </span>
        <span
          style={{ fontSize: 10, fontFamily: font.mono, color: source.color }}
        >
          {source.text}
        </span>
        <span style={{ flex: 1 }} />
        <span
          style={{
            fontSize: 10,
            fontFamily: font.mono,
            color: colors.textFaint,
          }}
        >
          {sinceLabel(node.created_at)}
        </span>
      </div>

      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: 6,
          minHeight: 22,
        }}
      >
        {aliasEdit ? (
          <>
            <input
              type="text"
              autoFocus
              value={aliasDraft}
              placeholder={'Alias — e.g. "gold master", "booru short"'}
              onChange={(event) => onAliasDraft(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter") saveAlias();
                if (event.key === "Escape") {
                  onAliasEdit(false);
                  onAliasDraft("");
                }
              }}
              style={aliasInputStyle}
            />
            <LinkAction color={colors.ok} onClick={saveAlias}>
              save
            </LinkAction>
          </>
        ) : node.alias ? (
          <>
            <AliasChip alias={node.alias} />
            <LinkAction
              color={colors.textMuted}
              onClick={() => {
                onAliasEdit(true);
                onAliasDraft(node.alias);
              }}
            >
              rename
            </LinkAction>
            <LinkAction
              color={colors.textMuted}
              onClick={() => {
                setAlias.mutate({ revision_id: node.id, alias: "" });
                notify(`Alias removed from ${node.label}`);
              }}
            >
              remove
            </LinkAction>
          </>
        ) : (
          <LinkAction
            color={colors.info}
            onClick={() => {
              onAliasEdit(true);
              onAliasDraft("");
            }}
          >
            ✎ add alias…
          </LinkAction>
        )}
      </div>

      <div
        style={{
          fontSize: 10.5,
          fontFamily: font.mono,
          color: colors.textMuted,
        }}
      >
        {node.message || "—"} · {scoreLine(node)}
      </div>

      <div style={textBoxStyle}>{node.text}</div>

      {compare && !node.is_head && (
        <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
          <div
            style={{
              fontSize: 9.5,
              letterSpacing: "0.08em",
              textTransform: "uppercase",
              color: colors.ok,
              fontWeight: 600,
            }}
          >
            head — for comparison
          </div>
          <div style={compareBoxStyle}>{headText}</div>
        </div>
      )}

      <div
        style={{
          display: "flex",
          flexDirection: "column",
          gap: 7,
          borderTop: `1px solid ${colors.border}`,
          paddingTop: 12,
        }}
      >
        <ActionButton
          title="Move the shared head here — every dataset that follows the head switches to this text"
          disabled={node.is_head}
          background={node.is_head ? colors.toolbar : colors.okBg}
          border={node.is_head ? colors.border : colors.okBorder}
          color={node.is_head ? colors.textFaint : colors.ok}
          onClick={() => {
            setHead.mutate({ revision_id: node.id });
            notify(`${node.label} is now the head of ${mediaName}`);
          }}
        >
          {node.is_head ? "✓ Already the head" : "⌂ Use as head — all datasets follow"}
        </ActionButton>

        <ActionButton
          title="Freeze this dataset on this exact version — the head can move on without it"
          background={colors.pinBg}
          border={colors.warnBorder}
          color={colors.warn}
          onClick={() => {
            setPin.mutate({
              key: mediaKey,
              dataset_id: datasetId,
              caption_type: captionType,
              revision_id: pinnedHere ? null : node.id,
            });
            notify(
              pinnedHere
                ? `${datasetName} unpinned — follows head`
                : `${datasetName} pinned at ${node.label}`,
            );
          }}
        >
          {pinnedHere
            ? "📌 Unpin — follow head again"
            : `📌 Pin ${datasetName} here`}
        </ActionButton>

        <ActionButton
          title="Start a sub-tree from this version — pinned for this dataset only"
          background={colors.branchBg}
          border={colors.branchBorder}
          color={colors.mixed}
          onClick={() => {
            branch.mutate({
              dataset_id: datasetId,
              revision_id: node.id,
              label: node.alias,
            });
            notify(
              `Sub-tree started from ${node.label} — pinned for ${datasetName}`,
            );
          }}
        >
          ⑂ Branch from here — new sub-tree
        </ActionButton>

        <ActionButton
          background={colors.card}
          border={colors.borderControl}
          color={colors.textMutedAlt}
          onClick={() => {
            if (node.is_head) {
              notify("This version is the head — nothing to compare");
              return;
            }
            onCompare(!compare);
          }}
        >
          {compare && !node.is_head
            ? "⇄ Hide comparison"
            : "⇄ Compare with head"}
        </ActionButton>

        <ActionButton
          title={
            canDelete
              ? "Remove this version — its children reattach to its parent"
              : whyNotDelete
          }
          disabled={!canDelete}
          background={canDelete ? colors.dangerTint : colors.toolbar}
          border={canDelete ? colors.dangerBorder : colors.border}
          color={canDelete ? colors.danger : colors.textFaint}
          onClick={() => {
            if (!window.confirm(`Delete version ${node.label} of ${mediaName}?`)) {
              return;
            }
            remove.mutate({ revision_id: node.id });
            onDeleted();
            notify(`${node.label} deleted`);
          }}
        >
          ✕ Delete this version
        </ActionButton>

        {!canDelete && (
          <div
            style={{ fontSize: 10, color: colors.textFaint, lineHeight: 1.45 }}
          >
            {whyNotDelete}
          </div>
        )}
      </div>

      <div
        style={{
          fontSize: 10,
          color: colors.textFaint,
          lineHeight: 1.5,
          borderTop: `1px solid ${colors.border}`,
          paddingTop: 10,
        }}
      >
        “Use as head” moves every following dataset. “Pin” only freezes{" "}
        <span style={{ color: colors.textMuted, fontFamily: font.mono }}>
          {datasetName}
        </span>
        .
      </div>
    </div>
  );
}

interface BulkAction {
  key: string;
  icon: string;
  color: string;
  title: string;
  description: string;
  affected: string;
  enabled: boolean;
  danger?: boolean;
  hasInput?: boolean;
  toast: string;
  confirm?: string;
}

function BulkPanel({
  datasetId,
  datasetName,
  captionType,
  keys,
  rows,
  label,
  onLabel,
  notify,
}: {
  datasetId: number;
  datasetName: string;
  captionType: string;
  keys: string[];
  rows: Map<string, VersionRow>;
  label: string;
  onLabel: (label: string) => void;
  notify: (message: string) => void;
}) {
  const run = useVersionBulk();
  const selected = keys
    .map((key) => rows.get(key))
    .filter((row): row is VersionRow => !!row);
  const captioned = selected.filter((row) => row.versions > 0).length;
  const pinned = selected.filter((row) => row.pinned).length;
  const rollbackable = selected.filter((row) => row.can_rollback).length;
  const prunable = selected.reduce((total, row) => total + row.prunable, 0);

  const actions: BulkAction[] = [
    {
      key: "follow_head",
      icon: "⌂",
      color: colors.ok,
      title: "Follow head",
      description:
        "Release every pin — these media go back to tracking the newest shared version.",
      affected: `${pinned} pinned`,
      enabled: pinned > 0,
      toast: `${pinned} pin(s) released — following head`,
    },
    {
      key: "pin_current",
      icon: "📌",
      color: colors.warn,
      title: "Pin at current version",
      description: `Freeze each media on exactly what ${datasetName} shows right now. The head can move on without touching them.`,
      affected: `${captioned} media`,
      enabled: captioned > 0,
      toast: `${captioned} media pinned at their current version`,
    },
    {
      key: "rollback",
      icon: "↶",
      color: colors.info,
      title: "Roll back one version",
      description:
        "Pin each media to the parent of the version it currently shows. Media already at r1 are skipped.",
      affected: `${rollbackable} of ${keys.length}`,
      enabled: rollbackable > 0,
      toast: `${rollbackable} media rolled back one version`,
    },
    {
      key: "branch",
      icon: "⑂",
      color: colors.mixed,
      title: "New sub-tree from current",
      description: `Branch every selected caption from what it shows now; only ${datasetName} is pinned to the new branch — other datasets keep the head.`,
      affected: `${captioned} media`,
      enabled: captioned > 0,
      hasInput: true,
      toast: `Sub-tree created on ${captioned} media${
        label ? ` — “${label}”` : ""
      }`,
    },
    {
      key: "prune",
      icon: "🗑",
      color: colors.danger,
      title: "Delete superseded versions",
      description:
        "Drops every version that is neither a head nor pinned by any dataset. Current captions are untouched.",
      affected: `${prunable} versions`,
      enabled: prunable > 0,
      danger: true,
      confirm: `Delete ${prunable} superseded version(s) across ${keys.length} media? Current captions are kept.`,
      toast: `${prunable} superseded version(s) deleted`,
    },
  ];

  return (
    <div
      style={{
        flex: 1,
        minWidth: 0,
        overflowY: "auto",
        padding: 26,
        display: "flex",
        justifyContent: "center",
      }}
    >
      <div
        style={{
          width: "100%",
          maxWidth: 640,
          display: "flex",
          flexDirection: "column",
          gap: 14,
        }}
      >
        <div>
          <div style={{ fontSize: 16, fontWeight: 700, color: colors.text }}>
            {keys.length} media selected — bulk versioning
          </div>
          <div
            style={{ fontSize: 11, color: colors.textMuted, marginTop: 3 }}
          >
            Every action targets the{" "}
            <span style={{ fontFamily: font.mono, color: colors.mixed }}>
              .{captionType}
            </span>{" "}
            caption of the checked media, for{" "}
            <span style={{ fontFamily: font.mono, color: colors.mixed }}>
              {datasetName}
            </span>{" "}
            only. Other datasets keep what they point at.
          </div>
        </div>

        {actions.map((action) => (
          <div key={action.key} style={bulkCardStyle}>
            <span
              style={{
                flex: "none",
                width: 30,
                fontSize: 16,
                textAlign: "center",
                color: action.color,
              }}
            >
              {action.icon}
            </span>
            <div style={{ flex: 1, minWidth: 0 }}>
              <div
                style={{ fontSize: 12.5, fontWeight: 600, color: colors.text }}
              >
                {action.title}
              </div>
              <div
                style={{
                  fontSize: 10.5,
                  color: colors.textMuted,
                  lineHeight: 1.45,
                  marginTop: 2,
                }}
              >
                {action.description}
              </div>
              {action.hasInput && (
                <input
                  type="text"
                  value={label}
                  onChange={(event) => onLabel(event.target.value)}
                  placeholder={'Sub-tree label — e.g. "short booru phrasing"'}
                  style={bulkInputStyle}
                />
              )}
            </div>
            <span
              style={{
                flex: "none",
                fontSize: 10,
                fontFamily: font.mono,
                color: action.enabled ? colors.textMuted : colors.textFaint,
              }}
            >
              {action.affected}
            </span>
            <button
              type="button"
              disabled={!action.enabled}
              onClick={() => {
                if (action.confirm && !window.confirm(action.confirm)) return;
                run.mutate({
                  dataset_id: datasetId,
                  caption_type: captionType,
                  action: action.key,
                  keys,
                  label,
                });
                notify(action.toast);
              }}
              style={{
                flex: "none",
                padding: "6px 13px",
                borderRadius: radii.control,
                fontSize: 11,
                fontWeight: 600,
                fontFamily: font.sans,
                cursor: action.enabled ? "pointer" : "default",
                border: `1px solid ${
                  !action.enabled
                    ? colors.border
                    : action.danger
                      ? colors.dangerBorder
                      : colors.borderControl
                }`,
                background: !action.enabled
                  ? colors.toolbar
                  : action.danger
                    ? colors.dangerTint
                    : colors.card,
                color: !action.enabled
                  ? colors.textFaint
                  : action.danger
                    ? colors.danger
                    : colors.text,
              }}
            >
              {action.danger ? "Delete" : "Run"}
            </button>
          </div>
        ))}
      </div>
    </div>
  );
}

function ActionButton({
  children,
  title,
  disabled,
  background,
  border,
  color,
  onClick,
}: {
  children: React.ReactNode;
  title?: string;
  disabled?: boolean;
  background: string;
  border: string;
  color: string;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      title={title}
      disabled={disabled}
      onClick={onClick}
      style={{
        padding: "8px 0",
        border: `1px solid ${border}`,
        borderRadius: 7,
        background,
        color,
        fontSize: 11.5,
        fontWeight: 600,
        fontFamily: font.sans,
        cursor: disabled ? "default" : "pointer",
      }}
    >
      {children}
    </button>
  );
}

function LinkAction({
  children,
  color = colors.accent,
  onClick,
}: {
  children: React.ReactNode;
  color?: string;
  onClick: () => void;
}) {
  return (
    <span
      onClick={onClick}
      style={{ fontSize: 10.5, color, cursor: "pointer" }}
    >
      {children}
    </span>
  );
}

/** Dot colour of a tree node: head, pinned anywhere, sub-tree, plain. */
function dotColor(node: VersionNode): string {
  if (node.is_head) return colors.ok;
  if (node.pins.length) return colors.warn;
  if (node.depth > 0) return colors.mixed;
  return colors.borderHover;
}

/** The three caption scores of a revision, or a dash when never scored. */
function scoreLine(node: VersionNode): string {
  const parts = (["siglip2", "clip", "blip"] as const)
    .map((kind) => [kind, node.scores[kind]] as const)
    .filter(([, score]) => score != null)
    .map(([kind, score]) => `${kind} ${Math.round(score as number)}`);
  return parts.length ? parts.join(" · ") : "no score";
}

/** "2 h ago" from an SQLite UTC timestamp. */
function sinceLabel(createdAt: string): string {
  const stamp = Date.parse(`${(createdAt || "").replace(" ", "T")}Z`);
  if (Number.isNaN(stamp)) return "";
  const minutes = Math.floor((Date.now() - stamp) / 60000);
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours} h ago`;
  return `${Math.floor(hours / 24)} d ago`;
}

const overlayStyle = {
  position: "fixed",
  inset: 0,
  zIndex: 860,
  background: colors.versions,
  display: "flex",
  flexDirection: "column",
} as const;

const headerStyle = {
  flex: "none",
  display: "flex",
  alignItems: "center",
  gap: 12,
  padding: "10px 18px",
  borderBottom: `1px solid ${colors.border}`,
  background: colors.toolbar,
} as const;

const closeButtonStyle = {
  padding: "6px 12px",
  border: `1px solid ${colors.borderControl}`,
  borderRadius: radii.control,
  background: colors.card,
  color: colors.textSecondary,
  fontSize: 11.5,
  fontWeight: 600,
  fontFamily: font.sans,
  cursor: "pointer",
} as const;

const mediaColumnStyle = {
  width: 284,
  flex: "none",
  display: "flex",
  flexDirection: "column",
  borderRight: `1px solid ${colors.border}`,
  background: colors.input,
} as const;

const mediaHeaderStyle = {
  flex: "none",
  display: "flex",
  alignItems: "center",
  gap: 7,
  padding: "9px 12px",
  borderBottom: `1px solid ${colors.border}`,
} as const;

const detailColumnStyle = {
  width: 330,
  flex: "none",
  overflowY: "auto",
  borderLeft: `1px solid ${colors.border}`,
  background: colors.input,
  padding: 16,
  display: "flex",
  flexDirection: "column",
  gap: 12,
} as const;

const badgeStyle = {
  fontSize: 9,
  fontFamily: font.mono,
  padding: "1px 6px",
  borderRadius: 8,
  border: `1px solid ${colors.borderControl}`,
} as const;

const textBoxStyle = {
  background: colors.toolbar,
  border: `1px solid ${colors.border}`,
  borderRadius: 7,
  padding: "10px 11px",
  fontSize: 11.5,
  color: colors.textSecondary,
  lineHeight: 1.55,
  maxHeight: 180,
  overflowY: "auto",
  whiteSpace: "pre-wrap",
} as const;

const compareBoxStyle = {
  background: colors.compareBg,
  border: `1px solid ${colors.okBorder}`,
  borderRadius: 7,
  padding: "10px 11px",
  fontSize: 11,
  color: colors.compareText,
  lineHeight: 1.5,
  maxHeight: 140,
  overflowY: "auto",
  whiteSpace: "pre-wrap",
} as const;

const aliasInputStyle = {
  flex: 1,
  background: colors.input,
  border: `1px solid ${colors.groundingBorder}`,
  borderRadius: radii.control,
  color: colors.text,
  padding: "4px 8px",
  fontSize: 10.5,
  fontFamily: font.mono,
} as const;

const bulkCardStyle = {
  display: "flex",
  alignItems: "center",
  gap: 12,
  padding: "13px 14px",
  border: `1px solid ${colors.border}`,
  borderRadius: radii.panel,
  background: colors.toolbar,
} as const;

const bulkInputStyle = {
  marginTop: 7,
  width: "100%",
  background: colors.input,
  border: `1px solid ${colors.borderControl}`,
  borderRadius: radii.control,
  color: colors.text,
  padding: "6px 8px",
  fontSize: 11,
  fontFamily: font.sans,
} as const;

const toastStyle = {
  position: "absolute",
  left: "50%",
  bottom: 22,
  transform: "translateX(-50%)",
  background: colors.okBg,
  border: `1px solid ${colors.okBorder}`,
  color: colors.okText,
  fontSize: 11.5,
  fontFamily: font.mono,
  padding: "8px 16px",
  borderRadius: radii.card,
} as const;
