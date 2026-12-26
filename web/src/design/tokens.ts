/**
 * Design tokens — the single source of truth for the Caption Forge look.
 *
 * Mirrors the redesign handoff (dark, dense, Lightroom/DaVinci vibe). Every
 * component reads colours, radii and type from here rather than hard-coding
 * hex values, so the palette stays consistent and tweakable in one place.
 */

export const colors = {
  // Backgrounds
  app: "#131418",
  panel: "#17181d",
  toolbar: "#15161b",
  card: "#1b1d22",
  raised: "#22242b",
  input: "#131418",

  // Borders
  border: "#24262d",
  borderControl: "#2c2f38",
  borderHover: "#3a3d47",

  // Text
  text: "#e6e7ea",
  textSecondary: "#d5d7dc",
  textSecondaryAlt: "#c9cbd1",
  textMuted: "#8b8e98",
  textMutedAlt: "#9a9ba2",
  textFaint: "#5c5f6a",

  // Accent (ember)
  accent: "#e8935a",
  accentHover: "#f0aa78",
  onAccent: "#1a1105",
  accentTint: "#26221d",
  accentTintAlt: "#241d12",
  accentBorder: "#4a3a22",

  // Status
  ok: "#6fbf73",
  warn: "#e0b356",
  danger: "#e06c5c",
  // Muted surfaces of the two alert colours — a badge or a pill that has to
  // say "look" without shouting: a detached family, a media the balancer
  // dropped out of the train set.
  warnBg: "#2e2513",
  warnBorder: "#4a3d22",
  dangerBg: "#2a1715",
  info: "#6fa8dc",
  fav: "#e06c9d",
  greenAlt: "#8bc48a",
  // Composition (Depth-Anything V2) — the re-skin signal fused into the
  // auto-builder's Proximity graph and the depth index step's dot.
  composition: "#5ac7c0",

  // Grounding (SigLIP) — its own cool-blue surface, so the grounding card
  // reads as a measurement panel rather than another ember-accented action.
  grounding: "#6fa8dc",
  groundingBg: "#141b22",
  groundingBorder: "#2e3a4a",
  groundingBtn: "#1b2530",
  groundingBtnHover: "#20303f",

  // Video alias (clips) — a cool blue, so a trimmed video segment never reads
  // as an image crop (which owns the ember accent). The playhead stays ember:
  // it is the one moving thing, and must not blend into the segment.
  clip: "#6fa8dc",
  clipHover: "#8dbce8",
  onClip: "#0d1420",
  clipPill: "#14202e",
  clipTint: "#18222e",
  clipPanel: "#101822",
  clipBorder: "#24405c",
  clipHoverBg: "#182a3c",
  clipTrack: "#101116",
  // The ▶ duration badge on a video thumbnail: the clip blue lightened, so it
  // stays readable over a bright frame, on a near-opaque dark plate.
  duration: "#8fbde8",
  durationBg: "rgba(8,12,18,0.88)",
  durationBorder: "rgba(111,168,220,0.45)",

  // Watermark Lab — a dedicated violet surface, so everything that touches
  // virtual patches reads apart from the ember actions and the blue grounding.
  watermark: "#a78bda",
  watermarkStrong: "#6d4fa8",
  watermarkBg: "#1c1826",
  watermarkBtn: "#1e1a2a",
  watermarkBorder: "rgba(167,139,218,0.4)",
  watermarkBorderSoft: "rgba(167,139,218,0.35)",
  watermarkZoneDetected: "rgba(224,108,92,0.85)",
  watermarkZonePatched: "rgba(167,139,218,0.75)",
  // "watermarked" (still-detected) status: amber. Patched/flattened ride the
  // violet accent above; clean is the ok green.
  watermarkAmber: "#e0b356",
  watermarkAmberBg: "#2a2312",

  // Balance — the sibling-overlap violet: a media landing in two families at
  // once is worth noticing, without being an error. Distinct from the ember
  // actions and from the Watermark Lab's own violet surface.
  mixed: "#c79be0",
  mixedHover: "#e0c7f2",
  mixedText: "#d5c3e8",
  mixedBg: "#2b2130",
  mixedPanel: "#221b28",
  mixedBorder: "#4a3a55",

  // Balance — the "exclude" surface: a family's negative words throw media
  // back out, so they read as a muted danger, never as an action.
  negLabel: "#b0685c",
  negText: "#d99a8e",
  negBg: "#241a18",
  negBorder: "#47302c",
  negBorderSoft: "#3a2b28",
  negMuted: "#8a5a50",

  // Caption versions overlay ("⑂ Versions") — the surfaces of a screen
  // that is all state: a version is followed, frozen, branched or dropped,
  // and each answer owns a tinted button/badge pair. The page sits a shade
  // below the app background so the tree reads as its own workspace.
  versions: "#0e0f12",
  okBg: "#1d2b1f",
  okBorder: "#2f4a33",
  okText: "#8fd194",
  pinBg: "#2b2417",
  branchBg: "#221d2e",
  branchBorder: "#3d3352",
  dangerTint: "#2b1a18",
  dangerBorder: "#4a2a26",
  aliasBg: "#1a2430",
  pickedBg: "#1a2027",
  pickedBorder: "#3a5a7a",
  compareBg: "#141a15",
  compareText: "#b9c9ba",

  // Tag categories
  catCharacter: "#e06c9d",
  catFraming: "#e0b356",
  catSetting: "#6fa8dc",
  catStyle: "#8bc48a",
  catGeneral: "#9a9ba2",
} as const;

export const radii = {
  card: 8,
  panel: 9,
  control: 6,
  modal: 12,
  chip: 10,
} as const;

export const font = {
  sans: "'IBM Plex Sans', sans-serif",
  mono: "'IBM Plex Mono', monospace",
  base: 13,
} as const;

export const shadow = {
  modal: "0 24px 80px rgba(0,0,0,0.6)",
} as const;

/** Quality badge colour by normalized score (0-100). */
export function qualityColor(score: number | null | undefined): string {
  if (score == null) return colors.textFaint;
  if (score >= 90) return colors.info;
  if (score >= 75) return colors.ok;
  if (score >= 60) return colors.warn;
  return colors.danger;
}

/**
 * Status colour of a grounded claim / tag against the validation threshold.
 *
 * The ramp of the handoff: at or above the threshold it is supported, within
 * 14 points below it is borderline, further down it is very likely absent.
 * A claim the user marked non-validated goes grey — it is out of the count.
 */
export const GROUNDING_AMBER_BAND = 14;

export function groundingColor(
  score: number,
  threshold: number,
  rejected = false,
): string {
  if (rejected) return colors.textFaint;
  if (score >= threshold) return colors.ok;
  if (score >= threshold - GROUNDING_AMBER_BAND) return colors.warn;
  return colors.danger;
}

/** Type badge colour of a model-profile family (see src/model_profiles.py). */
export function profileTypeColor(key: string): string {
  switch (key) {
    case "qwen3":
    case "qwen3.6":
    case "qwen3.8":
    case "qwen4":
      return colors.info;
    case "gemma3":
    case "gemma3n":
      return colors.greenAlt;
    case "gemma4":
      return colors.composition;
    case "mistral3":
      return colors.warn;
    case "llava":
      return colors.fav;
    default:
      return colors.catGeneral;
  }
}

/** Dot colour of an Index-pipeline step (src/index_steps.py keys). */
export function stepColor(key: string): string {
  switch (key) {
    case "thumbs":
      return colors.greenAlt;
    case "quality":
      return colors.info;
    case "embed":
      return colors.accent;
    case "depth":
      return colors.composition;
    case "wd14":
      return colors.fav;
    default:
      return colors.catGeneral;
  }
}

/** Toggle-chip dot colour of a Quality-report scorer. */
export function scorerColor(id: string): string {
  switch (id) {
    case "musiq":
      return colors.info;
    case "topiq_nr":
      return colors.greenAlt;
    case "laion_aes":
      return colors.fav;
    case "qalign":
      return colors.warn;
    case "dinov2":
      return colors.accent;
    default:
      return colors.catGeneral;
  }
}

/** Colour of a report row's tone. */
export function toneColor(tone: string): string {
  switch (tone) {
    case "ok":
      return colors.ok;
    case "warn":
      return colors.warn;
    case "danger":
      return colors.danger;
    case "info":
      return colors.info;
    case "composition":
      return colors.composition;
    default:
      return colors.textMuted;
  }
}

/**
 * Node palette of the composition map — the five coarse "visual style"
 * buckets (see `src/hue_bucket.py`). Colouring by style makes a re-skin
 * (same framing, different style) legible inside one framing cluster.
 */
export const compositionStyleColors: Record<string, string> = {
  warm: "#e0885a",
  cool: "#6fa8dc",
  neutral: "#9aa0aa",
  green: "#8bc48a",
  pink: "#e06c9d",
} as const;

export function styleColor(key: string): string {
  return compositionStyleColors[key] ?? colors.textMuted;
}

/** Cluster palette of the diversity map (wraps past six clusters). */
export const clusterColors = [
  colors.accent,
  colors.info,
  colors.greenAlt,
  colors.warn,
  colors.fav,
  colors.textMutedAlt,
] as const;

export function clusterColor(index: number): string {
  return clusterColors[index % clusterColors.length];
}

// The Balance sunburst does not pick from a fixed list: a root family takes
// a hue by its order and its descendants shade it, so a whole branch reads
// as one colour. See `lib/balance.ts` (ROOT_HUES / nodeColor).

/** Tag chip colour by category name (falls back to general grey). */
export function categoryColor(name: string | null | undefined): string {
  switch ((name || "").toLowerCase()) {
    case "character":
      return colors.catCharacter;
    case "framing":
      return colors.catFraming;
    case "setting":
      return colors.catSetting;
    case "style":
      return colors.catStyle;
    default:
      return colors.catGeneral;
  }
}

/** Review badge colour + short label by verdict. */
export function reviewBadge(label: string): { text: string; color: string } {
  switch (label) {
    case "ok":
      return { text: "OK", color: colors.ok };
    case "warn":
      return { text: "WARN", color: colors.warn };
    case "fix":
      return { text: "FIX", color: colors.info };
    default:
      return { text: "—", color: colors.textFaint };
  }
}

/** Watermark aggregate-status colour + short label (v2). */
export function watermarkStatus(
  status: string | null | undefined,
): { color: string; label: string } {
  switch (status) {
    case "flattened":
      return { color: colors.watermark, label: "flattened" };
    case "patched":
      return { color: colors.watermark, label: "patched" };
    case "detected":
      return { color: colors.watermarkAmber, label: "watermark" };
    default:
      return { color: colors.ok, label: "clean" };
  }
}

/** Watermark confidence-score colour by band (≥80 ok, ≥65 amber, else red). */
export function watermarkScore(score: number | null | undefined): string {
  if (score == null) return colors.textFaint;
  if (score >= 80) return colors.ok;
  if (score >= 65) return colors.warn;
  return colors.danger;
}

/** Deploy dot colour by backend status string (which is lower-case). */
export function deployColor(status: string | null | undefined): string {
  switch ((status ?? "").toLowerCase()) {
    case "green":
      return colors.ok;
    case "orange":
      return colors.warn;
    case "red":
      return colors.danger;
    default:
      return colors.textFaint;
  }
}

/**
 * Provenance badge of a caption revision (``source`` in
 * :mod:`src.caption_versions`). A revision written before the column
 * existed carries no source and reads as an em dash rather than a guess.
 */
export function versionSource(source: string): {
  text: string;
  color: string;
} {
  switch (source) {
    case "vlm":
      return { text: "VLM", color: colors.info };
    case "review":
      return { text: "review fix", color: colors.mixed };
    case "replace":
      return { text: "s&r", color: colors.warn };
    case "manual":
      return { text: "manual", color: colors.ok };
    case "deploy":
      return { text: "deploy", color: colors.accent };
    case "branch":
      return { text: "sub-tree", color: colors.mixed };
    default:
      return { text: "—", color: colors.textFaint };
  }
}

/**
 * State colour of a media row in the versions overlay: green follows the
 * shared head, amber is frozen on a version, purple is frozen on a
 * sub-tree, grey has no caption to version yet.
 */
export function versionStateColor(state: string): string {
  switch (state) {
    case "follow":
      return colors.ok;
    case "pinned":
      return colors.warn;
    case "branch":
      return colors.mixed;
    default:
      return colors.textFaint;
  }
}
