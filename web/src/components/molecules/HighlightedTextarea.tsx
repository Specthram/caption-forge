/**
 * A plain textarea that paints the live Search & replace term behind its
 * text.
 *
 * The highlight is a backdrop layer, not a replacement for the editor: the
 * textarea keeps its own visible text, caret and selection, and the layer
 * underneath only draws a translucent rectangle behind each match. That keeps
 * the caption editable while a search is on — an earlier attempt hid the
 * textarea's text behind an opaque copy, which made typing feel broken.
 *
 * The runs are recomputed from the current value, so editing a match away
 * simply stops highlighting it, and a term that no longer occurs paints
 * nothing.
 */

import type { CSSProperties, RefObject } from "react";
import { useEffect, useRef } from "react";
import { colors, font } from "../../design/tokens";
import { highlightAll } from "../../lib/captionSnippet";

/** Box and type metrics both layers must share, or the marks drift. */
const SHARED: CSSProperties = {
  margin: 0,
  padding: 8,
  borderWidth: 1,
  borderStyle: "solid",
  borderRadius: 6,
  boxSizing: "border-box",
  fontFamily: font.sans,
  fontSize: 12,
  lineHeight: 1.45,
  letterSpacing: "normal",
  whiteSpace: "pre-wrap",
  overflowWrap: "break-word",
  // Reserve the scrollbar's width on both layers, so a caption long enough to
  // scroll does not narrow the textarea's lines out of step with the marks.
  scrollbarGutter: "stable",
};

export function HighlightedTextarea({
  value,
  onChange,
  term,
  ignoreCase = true,
  rows = 6,
  textareaRef,
}: {
  value: string;
  onChange: (value: string) => void;
  /** The live search term; empty (or absent) paints no highlight. */
  term?: string;
  ignoreCase?: boolean;
  rows?: number;
  textareaRef?: RefObject<HTMLTextAreaElement>;
}) {
  const backdropRef = useRef<HTMLDivElement>(null);
  const ownRef = useRef<HTMLTextAreaElement>(null);
  const editor = textareaRef ?? ownRef;
  const segments = term ? highlightAll(value, term, ignoreCase) : null;

  // Typing near the bottom scrolls the textarea by moving the caret, which
  // the scroll handler alone does not always cover: re-sync on every change.
  useEffect(() => {
    if (backdropRef.current && editor.current) {
      backdropRef.current.scrollTop = editor.current.scrollTop;
    }
  }, [value, editor]);

  return (
    <div style={{ position: "relative" }}>
      {/* The input's own fill, painted first: the textarea has to stay
          transparent for the marks below it to show through. */}
      <div
        aria-hidden
        style={{
          position: "absolute",
          inset: 0,
          borderRadius: 6,
          background: colors.input,
        }}
      />
      {segments && (
        <div
          ref={backdropRef}
          aria-hidden
          style={{
            ...SHARED,
            position: "absolute",
            inset: 0,
            borderColor: "transparent",
            // Only the marks are visible: the runs are here to place them.
            color: "transparent",
            background: "transparent",
            overflow: "hidden",
            pointerEvents: "none",
          }}
        >
          {segments.map((seg, index) =>
            seg.hit ? (
              <mark
                key={index}
                style={{
                  background: "rgba(224,179,86,0.32)",
                  color: "transparent",
                  borderRadius: 2,
                }}
              >
                {seg.text}
              </mark>
            ) : (
              <span key={index}>{seg.text}</span>
            ),
          )}
          {/* A trailing newline is not laid out; pad so the last line of the
              backdrop keeps pace with the textarea. */}
          {"\n"}
        </div>
      )}
      <textarea
        ref={editor}
        value={value}
        onChange={(event) => onChange(event.target.value)}
        onScroll={(event) => {
          if (backdropRef.current) {
            backdropRef.current.scrollTop = event.currentTarget.scrollTop;
          }
        }}
        rows={rows}
        style={{
          ...SHARED,
          position: "relative",
          display: "block",
          width: "100%",
          borderColor: colors.borderControl,
          // Transparent, so the marks underneath show through the text.
          background: "transparent",
          color: colors.text,
          caretColor: colors.text,
          resize: "vertical",
          overflowY: "auto",
        }}
      />
    </div>
  );
}
