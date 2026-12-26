/**
 * The frame rule of a video profile, typed as it is written: `[17] n + [5]`.
 *
 * A trainer only accepts certain frame counts — `mod * n + base`: 4n+1 for
 * Wan, 8n+1 for LTX, 17n+5 for another. Both terms are free so any such
 * rule can be entered without a preset for it. The two boxes are local while
 * typing and reach the caller only on commit (blur or Enter), so a half-typed
 * `1` never rewrites a video's grid — the same discipline as the fps box.
 */

import { useEffect, useState } from "react";
import { colors, font } from "../../design/tokens";
import { MAX_RULE_TERM, ruleTerm } from "../../lib/clipFrames";
import type { FrameRule } from "../../lib/clipFrames";

/** A rule term as the box shows it; empty while no rule is agreed on. */
const shown = (value: number | undefined) =>
  value == null ? "" : String(value);

const inputStyle: React.CSSProperties = {
  width: 46,
  background: colors.input,
  border: `1px solid ${colors.borderControl}`,
  borderRadius: 5,
  color: colors.text,
  padding: "2px 5px",
  fontSize: 10,
  fontFamily: font.mono,
};

export function FrameRuleInput({
  rule,
  onCommit,
  title = "Valid frame counts are n × step + offset — e.g. 17n+5",
}: {
  /** The rule in force; `null` when several videos disagree. */
  rule: FrameRule | null;
  onCommit: (rule: FrameRule) => void;
  title?: string;
}) {
  const ruleMod = rule?.mod;
  const ruleBase = rule?.base;
  const [mod, setMod] = useState(shown(ruleMod));
  const [base, setBase] = useState(shown(ruleBase));

  useEffect(() => {
    setMod(shown(ruleMod));
    setBase(shown(ruleBase));
  }, [ruleMod, ruleBase]);

  const commit = () => {
    const wanted = { mod: Number(mod), base: Number(base) };
    if (
      mod.trim() === "" ||
      base.trim() === "" ||
      Number.isNaN(wanted.mod) ||
      Number.isNaN(wanted.base)
    ) {
      setMod(shown(ruleMod));
      setBase(shown(ruleBase));
      return;
    }
    const cleaned = { mod: ruleTerm(wanted.mod), base: ruleTerm(wanted.base) };
    setMod(String(cleaned.mod));
    setBase(String(cleaned.base));
    if (cleaned.mod !== ruleMod || cleaned.base !== ruleBase) {
      onCommit(cleaned);
    }
  };

  const bind = (setter: (value: string) => void) => ({
    type: "number" as const,
    min: 1,
    max: MAX_RULE_TERM,
    onChange: (event: React.ChangeEvent<HTMLInputElement>) =>
      setter(event.target.value),
    onBlur: commit,
    onKeyDown: (event: React.KeyboardEvent<HTMLInputElement>) => {
      if (event.key === "Enter") event.currentTarget.blur();
    },
    style: inputStyle,
  });

  return (
    <span
      title={title}
      style={{
        display: "inline-flex",
        alignItems: "center",
        gap: 4,
        fontFamily: font.mono,
        fontSize: 10,
        color: colors.textMuted,
      }}
    >
      <input {...bind(setMod)} value={mod} placeholder="—" aria-label="Step" />
      n +
      <input
        {...bind(setBase)}
        value={base}
        placeholder="—"
        aria-label="Offset"
      />
    </span>
  );
}
