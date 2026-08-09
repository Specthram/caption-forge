/**
 * The Balance tab's left rail: the family tree, saved with the dataset.
 *
 * The tree is rendered flat, depth-first, each card indented by its depth —
 * a nested container per level would eat the rail's 300px in three levels.
 * The panel edits a local draft and pushes the *whole* tree on each change:
 * it is small, always read whole, and one write keeps the server's copy and
 * the sunburst in step. Text fields (name, target) commit on blur, so typing
 * one does not fire a save per keystroke.
 *
 * A family matches on *tags*, so the word box completes against the tag
 * catalogue (see `WordInput`): a word only counts on an exact tag name, and
 * guessing one blind would silently produce an empty family.
 *
 * A sub-family **inherits** by default — it counts inside its parent and
 * reuses its excludes and any/all modes, which the card shows as dashed
 * ghost chips and greyed pills. Detaching it cuts every tie: it then matches
 * the whole dataset, and its target reads as a share of the dataset.
 *
 * The rail ends on the solver: two sliders (how far a family may sit from
 * its target, how many times one media may be repeated) and what they
 * produce — the train set after repeats, and what fell out of it.
 */

import { useEffect, useRef, useState } from "react";
import {
  useSaveBalanceSettings,
  useSaveBalanceTree,
  useTagCategories,
  useTagSearch,
} from "../../api/hooks";
import type { BalanceDistribution, BalanceNode } from "../../api/types";
import { Dot } from "../atoms";
import { colors, font, radii } from "../../design/tokens";
import {
  appendChild,
  effectiveRule,
  emptyNode,
  patchNode,
  removeNode,
} from "../../lib/balance";
import type { BalanceTreeRow } from "../../lib/balance";

interface BalanceGroupsPanelProps {
  datasetId: number;
  tree: BalanceNode[];
  distribution: BalanceDistribution | undefined;
  /** The measured rows, by node id — their counts and colours. */
  rows: Map<string, BalanceTreeRow>;
  /** The selected key, shared with the sunburst and the legend. */
  selected: string | null;
  /** The hovered key, shared the same way. */
  hovered: string | null;
  onSelect: (key: string) => void;
  onHover: (key: string | null) => void;
}

export function BalanceGroupsPanel({
  datasetId,
  tree,
  distribution,
  rows,
  selected,
  hovered,
  onSelect,
  onHover,
}: BalanceGroupsPanelProps) {
  const save = useSaveBalanceTree();
  const [draft, setDraft] = useState<BalanceNode[]>(tree);
  const [words, setWords] = useState<Record<string, string>>({});
  const [negatives, setNegatives] = useState<Record<string, string>>({});
  // Folding is a way of reading the rail, not a property of the tree: it
  // hides cards, never counts. Session-level, deliberately not persisted.
  const [folded, setFolded] = useState<Record<string, boolean>>({});

  // Follow the server's copy whenever it genuinely changes (another save, a
  // dataset switch) without stomping on what is being typed here.
  const serverKey = JSON.stringify(tree);
  useEffect(() => {
    setDraft(JSON.parse(serverKey) as BalanceNode[]);
  }, [serverKey]);

  const commit = (next: BalanceNode[]) => {
    setDraft(next);
    save.mutate({ dataset_id: datasetId, tree: next });
  };

  const addWord = (node: BalanceNode, typed: string) => {
    const word = typed.trim();
    setWords({ ...words, [node.id]: "" });
    if (!word) return;
    const exists = node.words.some(
      (existing) => existing.toLowerCase() === word.toLowerCase(),
    );
    if (exists) return;
    commit(patchNode(draft, node.id, { words: [...node.words, word] }));
  };

  const addNegative = (node: BalanceNode, typed: string) => {
    const word = typed.trim();
    setNegatives({ ...negatives, [node.id]: "" });
    if (!word) return;
    const exists = node.neg.some(
      (existing) => existing.toLowerCase() === word.toLowerCase(),
    );
    if (exists) return;
    commit(patchNode(draft, node.id, { neg: [...node.neg, word] }));
  };

  // Selecting a slice on the far side of the screen must land somewhere the
  // eye can follow: unfold whatever hides the family's card, then bring it
  // into view. Only on a *selection* — following the pointer would make the
  // rail jump around while reading the sunburst.
  const rail = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!selected) return;
    const hiding = ancestorsOf(draft, selected).filter((id) => folded[id]);
    if (hiding.length) {
      setFolded({
        ...folded,
        ...Object.fromEntries(hiding.map((id) => [id, false])),
      });
      return;
    }
    rail.current
      ?.querySelector(`[data-node="${CSS.escape(selected)}"]`)
      ?.scrollIntoView({ block: "nearest" });
  }, [selected, draft, folded]);

  return (
    <div
      ref={rail}
      onMouseLeave={() => onHover(null)}
      style={{
        width: 300,
        flexShrink: 0,
        display: "flex",
        flexDirection: "column",
        gap: 10,
        padding: 12,
        overflowY: "auto",
        background: colors.panel,
        borderRight: `1px solid ${colors.border}`,
      }}
    >
      <div
        style={{
          fontSize: 10,
          fontWeight: 600,
          letterSpacing: "0.08em",
          textTransform: "uppercase",
          color: colors.textMuted,
        }}
      >
        Families
      </div>
      <div style={{ fontSize: 10.5, lineHeight: 1.5, color: colors.textMuted }}>
        Exact tag match, case-insensitive, on each media's tags. Sub-families
        inherit their parent's tags, excludes and any/all mode (dashed chips)
        and count inside the parent. Detach one to match on the whole dataset
        instead. Targets are exposure % of the parent — an image matching two
        families counts fully in both, exactly as training sees it.
      </div>

      {visibleNodes(draft, folded).map(({ node, depth, parent }) => {
        const row = rows.get(node.id);
        const open = !folded[node.id];
        const isSelected = selected === node.id;
        const isHovered = hovered === node.id;
        // A root has nothing to inherit from; a detached child gave it up.
        const from = parent && node.inherit ? parent : null;
        const rule = effectiveRule(node, from);
        return (
          <div
            key={node.id}
            data-node={node.id}
            // The card is the third face of one family, with its slice and
            // its legend row: pointing at any of them lights the other two,
            // clicking any of them filters the grid. A click on a control
            // inside the card is an edit, never a selection.
            onMouseEnter={() => onHover(node.id)}
            onClick={(event) => {
              if (
                (event.target as HTMLElement).closest(
                  "input, button, textarea",
                )
              ) {
                return;
              }
              onSelect(node.id);
            }}
            style={{
              marginLeft: (depth - 1) * 14,
              display: "flex",
              flexDirection: "column",
              gap: 7,
              padding: "8px 10px",
              border: `1px solid ${
                isSelected
                  ? colors.borderHover
                  : isHovered
                    ? colors.textFaint
                    : colors.borderControl
              }`,
              borderRadius: radii.card,
              background: isSelected
                ? colors.raised
                : isHovered
                  ? colors.card
                  : colors.app,
              cursor: "pointer",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: 7 }}>
              <button
                title="Collapse / expand"
                onClick={() => setFolded({ ...folded, [node.id]: open })}
                style={chevronStyle}
              >
                {open ? "▾" : "▸"}
              </button>
              <span
                style={{
                  width: 9,
                  height: 9,
                  borderRadius: 3,
                  background: row?.color ?? colors.borderHover,
                  flexShrink: 0,
                }}
              />
              <input
                value={node.label}
                placeholder="Family name"
                onChange={(event) =>
                  setDraft(
                    patchNode(draft, node.id, { label: event.target.value }),
                  )
                }
                onBlur={() => commit(draft)}
                style={{
                  flex: 1,
                  minWidth: 0,
                  border: "none",
                  background: "transparent",
                  color: colors.text,
                  fontSize: 12,
                  fontWeight: 600,
                  outline: "none",
                }}
              />
              {parent && (
                <button
                  title={
                    node.inherit
                      ? `Inherits tags, excludes and any/all mode from "${parent.label || "parent"}" and counts inside it — click to detach`
                      : `Detached — matches the whole dataset, target is % of dataset — click to inherit from "${parent.label || "parent"}" again`
                  }
                  onClick={() =>
                    commit(
                      patchNode(draft, node.id, { inherit: !node.inherit }),
                    )
                  }
                  style={{
                    ...pillStyle,
                    fontSize: 8.5,
                    background: node.inherit ? colors.card : colors.warnBg,
                    border: `1px solid ${
                      node.inherit ? colors.borderControl : colors.warnBorder
                    }`,
                    color: node.inherit ? colors.textMuted : colors.warn,
                  }}
                >
                  {node.inherit ? "inherit" : "detached"}
                </button>
              )}
              <span
                title="Media matching this family"
                style={{
                  fontFamily: font.mono,
                  fontSize: 10.5,
                  color: row?.color ?? colors.textMuted,
                }}
              >
                {row?.count ?? 0}
              </span>
              <button
                title="Remove family and its sub-families"
                onClick={() => commit(removeNode(draft, node.id))}
                style={removeStyle}
              >
                ✕
              </button>
            </div>

            {open && (
              <>
                <SectionHead
                  label="Tags"
                  mode={rule.mode}
                  inherited={from !== null}
                  parentLabel={parent?.label}
                  onToggle={() =>
                    commit(
                      patchNode(draft, node.id, {
                        mode: node.mode === "all" ? "any" : "all",
                      }),
                    )
                  }
                />

                {(from !== null || node.words.length > 0) && (
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 5 }}>
                    {(from?.words ?? []).map((word) => (
                      <span
                        key={`ghost-${word}`}
                        title={
                          node.words.length
                            ? `Inherited from ${parent?.label || "parent"} — this family counts inside it, and its own tags narrow it further`
                            : `Inherited from ${parent?.label || "parent"} — what this family matches on until it has tags of its own`
                        }
                        style={{
                          ...ghostChipStyle,
                          // Live rule while the family adds nothing of its
                          // own: reading them as greyed-out would be a lie.
                          color: node.words.length
                            ? colors.textFaint
                            : colors.textMuted,
                        }}
                      >
                        {word}
                      </span>
                    ))}
                    {node.words.map((word) => (
                      <span key={word} style={chipStyle}>
                        {word}
                        <button
                          title="Remove tag"
                          onClick={() =>
                            commit(
                              patchNode(draft, node.id, {
                                words: node.words.filter(
                                  (other) => other !== word,
                                ),
                              }),
                            )
                          }
                          style={{ ...removeStyle, fontSize: 10 }}
                        >
                          ×
                        </button>
                      </span>
                    ))}
                  </div>
                )}

                <WordInput
                  value={words[node.id] ?? ""}
                  taken={node.words}
                  onChange={(next) => setWords({ ...words, [node.id]: next })}
                  onAdd={(word) => addWord(node, word)}
                />

                <SectionHead
                  label="Exclude"
                  mode={rule.neg_mode}
                  inherited={from !== null}
                  parentLabel={parent?.label}
                  negative
                  onToggle={() =>
                    commit(
                      patchNode(draft, node.id, {
                        neg_mode: node.neg_mode === "all" ? "any" : "all",
                      }),
                    )
                  }
                />

                {rule.neg.length > 0 && (
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 5 }}>
                    {(from?.neg ?? []).map((word) => (
                      <span
                        key={`ghost-neg-${word}`}
                        title={`Excluded via ${parent?.label || "parent"} — detach the family to drop it`}
                        style={ghostNegChipStyle}
                      >
                        − {word}
                      </span>
                    ))}
                    {node.neg.map((word) => (
                      <span key={word} style={negChipStyle}>
                        − {word}
                        <button
                          title="Remove negative tag"
                          onClick={() =>
                            commit(
                              patchNode(draft, node.id, {
                                neg: node.neg.filter(
                                  (other) => other !== word,
                                ),
                              }),
                            )
                          }
                          style={{
                            ...removeStyle,
                            fontSize: 10,
                            color: colors.negMuted,
                          }}
                        >
                          ×
                        </button>
                      </span>
                    ))}
                  </div>
                )}

                <WordInput
                  value={negatives[node.id] ?? ""}
                  taken={node.neg}
                  negative
                  onChange={(next) =>
                    setNegatives({ ...negatives, [node.id]: next })
                  }
                  onAdd={(word) => addNegative(node, word)}
                />

                <div
                  style={{ display: "flex", alignItems: "center", gap: 6 }}
                >
                  <span style={{ fontSize: 10, color: colors.textMuted }}>
                    Target
                  </span>
                  <input
                    value={node.target == null ? "" : String(node.target)}
                    placeholder="—"
                    inputMode="decimal"
                    onChange={(event) =>
                      setDraft(
                        patchNode(draft, node.id, {
                          target: parseTarget(event.target.value),
                        }),
                      )
                    }
                    onBlur={() => commit(draft)}
                    style={{
                      width: 34,
                      padding: "2px 4px",
                      textAlign: "right",
                      border: `1px solid ${colors.borderControl}`,
                      borderRadius: 4,
                      background: colors.input,
                      color: colors.text,
                      fontFamily: font.mono,
                      fontSize: 10.5,
                      outline: "none",
                    }}
                  />
                  <span
                    style={{
                      fontSize: 10,
                      color: colors.textFaint,
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                      whiteSpace: "nowrap",
                    }}
                  >
                    % of {row?.parent_label ?? "dataset"}
                  </span>
                  <div style={{ flex: 1 }} />
                  <button
                    onClick={() =>
                      commit(appendChild(draft, node.id, emptyNode()))
                    }
                    style={{
                      border: "none",
                      background: "transparent",
                      color: colors.accent,
                      fontSize: 10.5,
                      fontWeight: 600,
                      cursor: "pointer",
                      padding: 0,
                      whiteSpace: "nowrap",
                    }}
                  >
                    + sub-family
                  </button>
                </div>
              </>
            )}
          </div>
        );
      })}

      <button
        onClick={() => commit([...draft, emptyNode()])}
        style={{
          width: "100%",
          padding: "7px 0",
          border: `1px dashed ${colors.borderHover}`,
          borderRadius: radii.control,
          background: "transparent",
          color: colors.accent,
          fontSize: 11.5,
          fontWeight: 600,
          cursor: "pointer",
        }}
      >
        + Add family
      </button>

      <div
        style={{
          display: "flex",
          flexDirection: "column",
          gap: 4,
          paddingTop: 10,
          borderTop: `1px solid ${colors.border}`,
          fontSize: 11,
        }}
      >
        <SummaryRow
          label="Sibling overlaps"
          value={distribution?.overlaps ?? 0}
          color={
            (distribution?.overlaps ?? 0) > 0 ? colors.mixed : colors.textMuted
          }
        />
        <SummaryRow
          label="No match"
          value={distribution?.no_match ?? 0}
          color={colors.textMuted}
        />
      </div>

      <AutoBalance datasetId={datasetId} distribution={distribution} />

      <div style={{ fontSize: 10, color: colors.textFaint }}>
        This family tree is saved with the dataset and restored next time.
      </div>
    </div>
  );
}

/**
 * The solver's own block: what it is allowed to do, and what it did.
 *
 * Both sliders live on the dataset, so releasing one re-solves every repeat
 * count — hence the commit on release rather than on every pixel dragged.
 */
function AutoBalance({
  datasetId,
  distribution,
}: {
  datasetId: number;
  distribution: BalanceDistribution | undefined;
}) {
  const save = useSaveBalanceSettings();
  const tolerance = distribution?.tolerance ?? 1;
  const maxRepeats = distribution?.max_repeats ?? 20;
  const [draft, setDraft] = useState({ tolerance, maxRepeats });
  const serverKey = `${tolerance}/${maxRepeats}`;
  useEffect(() => {
    const [tol, cap] = serverKey.split("/");
    setDraft({ tolerance: Number(tol), maxRepeats: Number(cap) });
  }, [serverKey]);

  const commit = (next: { tolerance: number; maxRepeats: number }) =>
    save.mutate({
      dataset_id: datasetId,
      tolerance: next.tolerance,
      max_repeats: next.maxRepeats,
    });
  const excluded = distribution?.excluded ?? 0;
  const outOfTolerance = distribution?.out_of_tolerance ?? 0;

  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        gap: 8,
        paddingTop: 10,
        borderTop: `1px solid ${colors.border}`,
      }}
    >
      <div style={{ display: "flex", alignItems: "center" }}>
        <span
          style={{
            flex: 1,
            fontSize: 10,
            fontWeight: 600,
            letterSpacing: "0.08em",
            textTransform: "uppercase",
            color: colors.textMuted,
          }}
        >
          Auto-balance
        </span>
        <span
          style={{
            display: "flex",
            alignItems: "center",
            gap: 4,
            fontFamily: font.mono,
            fontSize: 9,
            color: colors.ok,
          }}
        >
          <Dot color={colors.ok} size={6} />
          live
        </span>
      </div>
      <div style={{ fontSize: 10, lineHeight: 1.5, color: colors.textMuted }}>
        Repeats per media are computed live from the targets, and written with
        the dataset — a deploy materialises them as they stand. The trainer
        does no maths of its own.
      </div>
      <Slider
        label="Tolerance"
        prefix="±"
        suffix="%"
        min={0}
        max={50}
        step={0.5}
        current={draft.tolerance}
        onChange={(value) => setDraft({ ...draft, tolerance: value })}
        onCommit={(value) => commit({ ...draft, tolerance: value })}
      />
      <Slider
        label="Max repeats / media"
        prefix="×"
        min={2}
        max={50}
        step={1}
        current={draft.maxRepeats}
        onChange={(value) => setDraft({ ...draft, maxRepeats: value })}
        onCommit={(value) => commit({ ...draft, maxRepeats: value })}
      />
      <SummaryRow
        label="Train set after repeats"
        value={`${distribution?.total ?? 0} → ${distribution?.exposure ?? 0}`}
        color={colors.text}
      />
      <SummaryRow
        label="Excluded (×0)"
        value={excluded}
        color={excluded ? colors.danger : colors.textMuted}
      />
      <SummaryRow
        label="Out of tolerance"
        value={outOfTolerance}
        color={outOfTolerance ? colors.warn : colors.ok}
      />
    </div>
  );
}

/**
 * One solver knob: a range to sweep it, and a box to type it exactly.
 *
 * The slider commits on release rather than on drag — every commit re-solves
 * the whole dataset — and the box commits on blur or Enter, so a value the
 * slider's step cannot land on is still reachable.
 */
function Slider({
  label,
  prefix = "",
  suffix = "",
  min,
  max,
  step,
  current,
  onChange,
  onCommit,
}: {
  label: string;
  prefix?: string;
  suffix?: string;
  min: number;
  max: number;
  step: number;
  current: number;
  onChange: (value: number) => void;
  onCommit: (value: number) => void;
}) {
  const [typed, setTyped] = useState<string | null>(null);
  const clamp = (value: number) => Math.max(min, Math.min(max, value));
  const commitTyped = () => {
    if (typed === null) return;
    const value = Number(typed.replace(",", "."));
    setTyped(null);
    if (Number.isNaN(value)) return;
    const bounded = clamp(value);
    onChange(bounded);
    onCommit(bounded);
  };
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
      <div style={{ display: "flex", alignItems: "center", fontSize: 11 }}>
        <span style={{ flex: 1, color: colors.textMuted }}>{label}</span>
        <span style={{ fontFamily: font.mono, color: colors.textMuted }}>
          {prefix}
        </span>
        <input
          value={typed ?? String(current)}
          inputMode="decimal"
          aria-label={label}
          onChange={(event) => setTyped(event.target.value)}
          onBlur={commitTyped}
          onKeyDown={(event) => {
            if (event.key === "Enter") event.currentTarget.blur();
            if (event.key === "Escape") setTyped(null);
          }}
          style={{
            width: 38,
            padding: "1px 3px",
            textAlign: "right",
            border: `1px solid ${colors.borderControl}`,
            borderRadius: 4,
            background: colors.input,
            color: colors.text,
            fontFamily: font.mono,
            fontSize: 10.5,
            outline: "none",
          }}
        />
        <span style={{ fontFamily: font.mono, color: colors.textMuted }}>
          {suffix}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={current}
        onChange={(event) => onChange(Number(event.target.value))}
        onPointerUp={(event) =>
          onCommit(Number((event.target as HTMLInputElement).value))
        }
        onKeyUp={(event) =>
          onCommit(Number((event.target as HTMLInputElement).value))
        }
        style={{ width: "100%", accentColor: colors.accent }}
      />
    </div>
  );
}

/** Read a typed target: empty means "no target", "40%" means 40. */
function parseTarget(raw: string): number | null {
  const text = raw.trim().replace("%", "");
  if (!text) return null;
  const value = Number(text);
  if (Number.isNaN(value)) return null;
  return Math.max(0, Math.min(100, value));
}

/** Return the ids of every family above `id`, root first (empty for a root). */
function ancestorsOf(
  tree: BalanceNode[],
  id: string,
  trail: string[] = [],
): string[] {
  for (const node of tree) {
    if (node.id === id) return trail;
    const deeper = ancestorsOf(node.children, id, [...trail, node.id]);
    if (deeper.length) return deeper;
  }
  return [];
}

/**
 * Return the tree flattened depth-first, minus everything under a folded
 * family. Folding hides cards only: the counts behind them keep counting.
 * Each entry carries its parent, which is what the card needs to draw the
 * rule it inherits.
 */
function visibleNodes(
  tree: BalanceNode[],
  folded: Record<string, boolean>,
  depth = 1,
  parent: BalanceNode | null = null,
): { node: BalanceNode; depth: number; parent: BalanceNode | null }[] {
  return tree.flatMap((node) => [
    { node, depth, parent },
    ...(folded[node.id]
      ? []
      : visibleNodes(node.children, folded, depth + 1, node)),
  ]);
}

/**
 * A section header of a family card: "Tags" (what brings a media in) or
 * "Exclude" (what throws it back out), each with the pill that toggles how
 * its list combines — ANY (one is enough) or ALL (every one required).
 *
 * An inheriting family does not own that choice: the pill then shows what
 * the parent decided, greyed and inert.
 */
function SectionHead({
  label,
  mode,
  inherited,
  parentLabel,
  negative = false,
  onToggle,
}: {
  label: string;
  mode: string;
  inherited: boolean;
  parentLabel?: string;
  negative?: boolean;
  onToggle: () => void;
}) {
  const own = negative
    ? "any = excluded if at least one tag matches · all = excluded only if every one matches"
    : "any = at least one tag matches · all = every tag must match";
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
      <span
        style={{
          fontSize: 9.5,
          fontWeight: 600,
          letterSpacing: "0.06em",
          textTransform: "uppercase",
          color: negative ? colors.negLabel : colors.textMuted,
        }}
      >
        {label}
      </span>
      <button
        title={
          inherited
            ? `Inherited from "${parentLabel || "parent"}" — detach the family to change it`
            : own
        }
        onClick={() => {
          if (!inherited) onToggle();
        }}
        style={{
          ...pillStyle,
          border: `1px solid ${
            negative ? colors.negBorder : colors.borderControl
          }`,
          background: negative ? colors.negBg : colors.card,
          color: inherited
            ? colors.textFaint
            : negative
              ? colors.negText
              : colors.textSecondaryAlt,
          cursor: inherited ? "default" : "pointer",
        }}
      >
        {mode}
      </button>
    </div>
  );
}

/**
 * The "add a tag" box of one family.
 *
 * A word only ever counts when it *equals* a tag name, so the box completes
 * against the tag catalogue: ↑/↓ walk the suggestions, Enter takes the
 * highlighted one — or, when none is highlighted, whatever was typed, since
 * a family may legitimately name a tag that does not exist yet. Nothing here
 * creates a tag: the catalogue is edited in the Tags workspace, this panel
 * only *references* it.
 */
function WordInput({
  value,
  taken,
  negative = false,
  onChange,
  onAdd,
}: {
  value: string;
  /** Words the family already holds — never suggested twice. */
  taken: string[];
  /** Whether this box feeds the exclusion list (red) or the match one. */
  negative?: boolean;
  onChange: (value: string) => void;
  onAdd: (word: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const [highlight, setHighlight] = useState(-1);
  const query = value.trim();
  const search = useTagSearch(query, query.length > 0 && open);
  const categories = useTagCategories();
  const colorById = new Map(
    (categories.data?.categories ?? []).map((category) => [
      category.id,
      category.color,
    ]),
  );
  const chosen = new Set(taken.map((word) => word.toLowerCase()));
  const suggestions = (search.data?.tags ?? []).filter(
    (tag) => !chosen.has(tag.name.toLowerCase()),
  );
  const visible = open && suggestions.length > 0;

  const add = (word: string) => {
    onAdd(word);
    setHighlight(-1);
    setOpen(false);
  };

  const onKeyDown = (event: React.KeyboardEvent<HTMLInputElement>) => {
    if (event.key === "Escape") {
      setOpen(false);
      return;
    }
    if (visible && (event.key === "ArrowDown" || event.key === "ArrowUp")) {
      event.preventDefault();
      const step = event.key === "ArrowDown" ? 1 : -1;
      const next = highlight + step;
      setHighlight(
        next < -1
          ? suggestions.length - 1
          : next >= suggestions.length
            ? -1
            : next,
      );
      return;
    }
    if (event.key !== "Enter") return;
    event.preventDefault();
    const picked = visible && highlight >= 0 ? suggestions[highlight] : null;
    add(picked ? picked.name : value);
  };

  return (
    <div style={{ position: "relative" }}>
      <input
        value={value}
        placeholder={
          negative ? "Add negative tag, press Enter" : "Add tag, press Enter"
        }
        onChange={(event) => {
          onChange(event.target.value);
          setHighlight(-1);
          setOpen(true);
        }}
        onFocus={() => setOpen(true)}
        // A click on a suggestion blurs the input first: let it land.
        onBlur={() => window.setTimeout(() => setOpen(false), 120)}
        onKeyDown={onKeyDown}
        style={{
          width: "100%",
          boxSizing: "border-box",
          padding: "5px 8px",
          border: `1px solid ${
            negative ? colors.negBorderSoft : colors.borderControl
          }`,
          borderRadius: radii.control,
          background: colors.input,
          color: negative ? colors.negText : colors.text,
          fontFamily: font.mono,
          fontSize: 11,
          outline: "none",
        }}
      />
      {visible && (
        <div
          style={{
            position: "absolute",
            top: "100%",
            left: 0,
            right: 0,
            zIndex: 30,
            marginTop: 2,
            maxHeight: 190,
            overflowY: "auto",
            background: colors.panel,
            border: `1px solid ${colors.borderHover}`,
            borderRadius: radii.control,
            boxShadow: "0 8px 24px rgba(0,0,0,0.4)",
          }}
        >
          {suggestions.map((tag, index) => (
            <div
              key={tag.id}
              onMouseEnter={() => setHighlight(index)}
              onMouseDown={(event) => event.preventDefault()}
              onClick={() => add(tag.name)}
              style={{
                display: "flex",
                alignItems: "center",
                gap: 6,
                padding: "4px 8px",
                background: index === highlight ? colors.raised : "transparent",
                color: colors.textSecondary,
                fontFamily: font.mono,
                fontSize: 11,
                cursor: "pointer",
              }}
            >
              <Dot
                color={colorById.get(tag.category_id) ?? colors.catGeneral}
                size={7}
              />
              {tag.name}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function SummaryRow({
  label,
  value,
  color,
}: {
  label: string;
  value: number | string;
  color: string;
}) {
  return (
    <div style={{ display: "flex", justifyContent: "space-between" }}>
      <span style={{ color: colors.textMuted, fontSize: 11 }}>{label}</span>
      <span style={{ fontFamily: font.mono, fontSize: 11, color }}>
        {value}
      </span>
    </div>
  );
}

const chevronStyle = {
  width: 12,
  flexShrink: 0,
  border: "none",
  background: "transparent",
  color: colors.textFaint,
  fontSize: 9,
  lineHeight: 1,
  cursor: "pointer",
  padding: 0,
} as const;

const removeStyle = {
  border: "none",
  background: "transparent",
  color: colors.textFaint,
  fontSize: 11,
  lineHeight: 1,
  cursor: "pointer",
  padding: 0,
} as const;

const pillStyle = {
  flexShrink: 0,
  padding: "1px 7px",
  borderRadius: 4,
  fontFamily: font.mono,
  fontSize: 9,
  fontWeight: 700,
  cursor: "pointer",
} as const;

const chipStyle = {
  display: "inline-flex",
  alignItems: "center",
  gap: 4,
  padding: "2px 7px",
  borderRadius: 5,
  border: `1px solid ${colors.borderControl}`,
  background: colors.card,
  color: colors.textSecondary,
  fontFamily: font.mono,
  fontSize: 10.5,
} as const;

/** An inherited chip: shown so the rule is readable, never editable here. */
const ghostChipStyle = {
  ...chipStyle,
  border: `1px dashed ${colors.borderHover}`,
  background: "transparent",
  color: colors.textMuted,
} as const;

const negChipStyle = {
  ...chipStyle,
  border: `1px solid ${colors.negBorder}`,
  background: colors.negBg,
  color: colors.negText,
} as const;

const ghostNegChipStyle = {
  ...chipStyle,
  border: `1px dashed ${colors.negBorder}`,
  background: "transparent",
  color: colors.negMuted,
} as const;
