/**
 * The Balance tab's left rail: the word groups, saved with the dataset.
 *
 * The panel edits a local draft and pushes the *whole* set on each change —
 * the set is small and always read whole, and a single write keeps the
 * server's copy and the donut in step. A group name is committed on blur, so
 * typing one does not fire a save per keystroke.
 */

import { useEffect, useState } from "react";
import { useSaveBalanceGroups } from "../../api/hooks";
import type { BalanceDistribution, BalanceGroup } from "../../api/types";
import { colors, font, radii } from "../../design/tokens";
import { groupColorMap } from "../../lib/balance";

interface BalanceGroupsPanelProps {
  datasetId: number;
  groups: BalanceGroup[];
  distribution: BalanceDistribution | undefined;
}

export function BalanceGroupsPanel({
  datasetId,
  groups,
  distribution,
}: BalanceGroupsPanelProps) {
  const save = useSaveBalanceGroups();
  const [draft, setDraft] = useState<BalanceGroup[]>(groups);
  const [words, setWords] = useState<Record<string, string>>({});

  // Follow the server's copy whenever it genuinely changes (another save, a
  // dataset switch) without stomping on what is being typed here.
  const serverKey = JSON.stringify(groups);
  useEffect(() => {
    setDraft(JSON.parse(serverKey) as BalanceGroup[]);
  }, [serverKey]);

  const commit = (next: BalanceGroup[]) => {
    setDraft(next);
    save.mutate({ dataset_id: datasetId, groups: next });
  };

  const patch = (id: string, partial: Partial<BalanceGroup>) =>
    draft.map((group) =>
      group.id === id ? { ...group, ...partial } : group,
    );

  const addWord = (group: BalanceGroup) => {
    const word = (words[group.id] ?? "").trim();
    setWords({ ...words, [group.id]: "" });
    if (!word) return;
    const exists = group.words.some(
      (existing) => existing.toLowerCase() === word.toLowerCase(),
    );
    if (exists) return;
    commit(patch(group.id, { words: [...group.words, word] }));
  };

  const colorOf = groupColorMap(draft);
  const counts = distribution?.group_counts ?? {};

  return (
    <div
      style={{
        width: 280,
        flexShrink: 0,
        display: "flex",
        flexDirection: "column",
        gap: 11,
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
        Word groups
      </div>
      <div style={{ fontSize: 10.5, lineHeight: 1.5, color: colors.textMuted }}>
        Exact match, case-insensitive — searched in the caption text and the
        tag list. A group can hold several spellings.
      </div>

      {draft.map((group) => (
        <div
          key={group.id}
          style={{
            display: "flex",
            flexDirection: "column",
            gap: 8,
            padding: "9px 10px",
            border: `1px solid ${colors.borderControl}`,
            borderRadius: radii.card,
            background: colors.app,
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 7 }}>
            <span
              style={{
                width: 9,
                height: 9,
                borderRadius: 3,
                background: colorOf[group.id],
                flexShrink: 0,
              }}
            />
            <input
              value={group.label}
              placeholder="Group name"
              onChange={(event) =>
                setDraft(patch(group.id, { label: event.target.value }))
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
            <span
              style={{
                fontFamily: font.mono,
                fontSize: 10.5,
                color: colorOf[group.id],
              }}
            >
              {counts[group.id] ?? 0}
            </span>
            <button
              title="Remove group"
              onClick={() =>
                commit(draft.filter((other) => other.id !== group.id))
              }
              style={removeStyle}
            >
              ✕
            </button>
          </div>

          {group.words.length > 0 && (
            <div style={{ display: "flex", flexWrap: "wrap", gap: 5 }}>
              {group.words.map((word) => (
                <span key={word} style={chipStyle}>
                  {word}
                  <button
                    title="Remove word"
                    onClick={() =>
                      commit(
                        patch(group.id, {
                          words: group.words.filter(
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

          <input
            value={words[group.id] ?? ""}
            placeholder="Add word, press Enter"
            onChange={(event) =>
              setWords({ ...words, [group.id]: event.target.value })
            }
            onKeyDown={(event) => {
              if (event.key !== "Enter") return;
              event.preventDefault();
              addWord(group);
            }}
            style={{
              width: "100%",
              boxSizing: "border-box",
              padding: "5px 8px",
              border: `1px solid ${colors.borderControl}`,
              borderRadius: radii.control,
              background: colors.input,
              color: colors.text,
              fontFamily: font.mono,
              fontSize: 11,
              outline: "none",
            }}
          />
        </div>
      ))}

      <button
        onClick={() =>
          commit([...draft, { id: newGroupId(), label: "", words: [] }])
        }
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
        + Add group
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
          label="Multiple groups"
          value={distribution?.mixed_media ?? 0}
          color={
            (distribution?.mixed_media ?? 0) > 0
              ? colors.mixed
              : colors.textMuted
          }
        />
        <SummaryRow
          label="No match"
          value={distribution?.no_match_media ?? 0}
          color={colors.textMuted}
        />
      </div>
      <div style={{ fontSize: 10, color: colors.textFaint }}>
        This word set is saved with the dataset and restored next time.
      </div>
    </div>
  );
}

function SummaryRow({
  label,
  value,
  color,
}: {
  label: string;
  value: number;
  color: string;
}) {
  return (
    <div style={{ display: "flex", justifyContent: "space-between" }}>
      <span style={{ color: colors.textMuted }}>{label}</span>
      <span style={{ fontFamily: font.mono, color }}>{value}</span>
    </div>
  );
}

/** A group id only has to be stable and unique within the dataset. */
function newGroupId(): string {
  return `g${Math.random().toString(36).slice(2, 10)}`;
}

const removeStyle = {
  border: "none",
  background: "transparent",
  color: colors.textFaint,
  fontSize: 11,
  lineHeight: 1,
  cursor: "pointer",
  padding: 0,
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
