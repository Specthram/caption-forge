/**
 * Build a highlighted, context-centred excerpt of a caption around a live
 * search term — what the caption grid shows on each card while a Search &
 * replace "find" is active.
 *
 * The excerpt is a window of roughly a few lines centred on the first match,
 * with a little text before and after so the term reads in context. Every
 * occurrence inside that window is flagged so the card can highlight it. The
 * match is located the same way the backend filters (literal, optionally
 * case-insensitive), so a card only ever renders a snippet the grid kept.
 */

/** One run of the excerpt: `hit` marks the searched term (highlighted). */
export interface SnippetSegment {
  text: string;
  hit: boolean;
}

export interface CaptionSnippet {
  segments: SnippetSegment[];
  /** The window starts mid-caption — render a leading ellipsis. */
  leadEllipsis: boolean;
  /** The window ends before the caption does — render a trailing ellipsis. */
  trailEllipsis: boolean;
}

/** Characters of context kept on each side of the match (~a couple lines). */
const CONTEXT = 80;

/**
 * Split ``text`` into runs, flagging every literal occurrence of ``term`` as
 * a hit — the whole-text version of :func:`captionSnippet`, used to highlight
 * the focused caption in the detail-panel editor. Always returns at least one
 * run so the caller can render the text unchanged when nothing matches (an
 * empty term or no occurrence yields a single non-hit run).
 */
export function highlightAll(
  text: string,
  term: string,
  ignoreCase: boolean,
): SnippetSegment[] {
  if (!term || !text) return [{ text: text ?? "", hit: false }];
  const hay = ignoreCase ? text.toLowerCase() : text;
  const needle = ignoreCase ? term.toLowerCase() : term;
  const segments: SnippetSegment[] = [];
  let i = 0;
  while (i < text.length) {
    const idx = hay.indexOf(needle, i);
    if (idx < 0) {
      segments.push({ text: text.slice(i), hit: false });
      break;
    }
    if (idx > i) segments.push({ text: text.slice(i, idx), hit: false });
    segments.push({ text: text.slice(idx, idx + needle.length), hit: true });
    i = idx + needle.length;
  }
  return segments;
}

/**
 * Return the highlighted excerpt of ``caption`` around ``term``, or ``null``
 * when the term is empty or does not occur (the card then falls back to its
 * plain caption preview).
 */
export function captionSnippet(
  caption: string,
  term: string,
  ignoreCase: boolean,
): CaptionSnippet | null {
  if (!term || !caption) return null;
  const hay = ignoreCase ? caption.toLowerCase() : caption;
  const needle = ignoreCase ? term.toLowerCase() : term;
  const first = hay.indexOf(needle);
  if (first < 0) return null;

  let start = Math.max(0, first - CONTEXT);
  let end = Math.min(caption.length, first + needle.length + CONTEXT);
  // Snap the cut to word boundaries so context words are not sliced in half.
  if (start > 0) {
    const space = caption.indexOf(" ", start);
    if (space >= 0 && space < first) start = space + 1;
  }
  if (end < caption.length) {
    const space = caption.lastIndexOf(" ", end);
    if (space > first + needle.length) end = space;
  }

  const windowText = caption.slice(start, end);
  const windowHay = ignoreCase ? windowText.toLowerCase() : windowText;
  const segments: SnippetSegment[] = [];
  let i = 0;
  while (i < windowText.length) {
    const idx = windowHay.indexOf(needle, i);
    if (idx < 0) {
      segments.push({ text: windowText.slice(i), hit: false });
      break;
    }
    if (idx > i) segments.push({ text: windowText.slice(i, idx), hit: false });
    segments.push({
      text: windowText.slice(idx, idx + needle.length),
      hit: true,
    });
    i = idx + needle.length;
  }

  return {
    segments,
    leadEllipsis: start > 0,
    trailEllipsis: end < caption.length,
  };
}
