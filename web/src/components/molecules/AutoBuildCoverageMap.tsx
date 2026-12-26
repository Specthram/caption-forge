/**
 * The Studio's coverage map: a PCA projection of the DINOv2 vectors of the
 * pool, coloured by role — orange picks, grey candidates, blue example
 * seeds — over a density heatmap so a dense corpus stays readable. Grey
 * candidates are a viewport-culled, stride-sampled cap that grows as you
 * zoom (LOD); past ~2.8× points become mini-thumbnails. Wheel and
 * double-click zoom anchor on the cursor (max 10×); dragging with the left
 * or middle button pans 1:1. When a pick is selected for replacement the
 * grey points become click targets that swap it in.
 *
 * The points are painted on a canvas: the map covers the whole library, and
 * one DOM node per media made every hover and zoom lag. An SVG on top holds
 * the few shapes that are not points (zones, rings) and takes the pointer
 * events; the point under the cursor is found by distance.
 */

import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { colors } from "../../design/tokens";
import { useAutobuildMediaName } from "../../api/hooks";
import type { AutobuildCluster } from "../../api/types";
import {
  densityGrid,
  flattenPoints,
  nearestPoint,
  type CoverageMapPayload,
} from "../../lib/coverageMap";
import { useStudioHover } from "../../store/studioHoverStore";

const MIN_ZOOM = 1;
const MAX_ZOOM = 10;
const WHEEL_IN = 1.25;
const WHEEL_OUT = 0.8;
const DBLCLICK_IN = 1.6;
const THUMB_ZOOM = 2.8;
const GREY_BASE_CAP = 170;
const THUMB_CAP = 90;
const HEAT_COLUMNS = 20;
const HEAT_ROWS = 15;
/** How close to a point the cursor must be, in viewBox units on screen. */
const HIT_RADIUS = 2.6;
/** A press that moves further than this many pixels is a pan, not a click. */
const DRAG_SLOP = 3;
/** Decoded thumbnails kept for the zoomed-in view. */
const IMAGE_CACHE_CAP = 600;

const ROLE_LABEL: Record<string, string> = {
  pick: "pick — chosen by the engine",
  candidate: "candidate — not selected",
  seed: "seed — your example",
};

const thumbUrl = (id: number) => `/api/media/${id}/thumb`;

interface View {
  zoom: number;
  tx: number;
  ty: number;
}

const HOME: View = { zoom: 1, tx: 0, ty: 0 };

/** Zoom by a factor while keeping the (mx, my) viewBox position in place. */
function zoomed(view: View, factor: number, mx: number, my: number): View {
  const zoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, view.zoom * factor));
  if (zoom <= MIN_ZOOM) return HOME;
  const f = zoom / view.zoom;
  return {
    zoom,
    tx: mx - (mx - view.tx) * f,
    ty: my - (my - view.ty) * f,
  };
}

/** Draw an image cropped to fill a box, like CSS `object-fit: cover`. */
function drawCover(
  ctx: CanvasRenderingContext2D,
  image: HTMLImageElement,
  x: number,
  y: number,
  w: number,
  h: number,
) {
  const scale = Math.max(w / image.naturalWidth, h / image.naturalHeight);
  const sw = w / scale;
  const sh = h / scale;
  ctx.drawImage(
    image,
    (image.naturalWidth - sw) / 2,
    (image.naturalHeight - sh) / 2,
    sw,
    sh,
    x,
    y,
    w,
    h,
  );
}

export function AutoBuildCoverageMap({
  map,
  clusters,
  clusterHighlight,
  colorByCluster,
  selectedPick,
  onReplacePick,
}: {
  map: CoverageMapPayload;
  clusters: AutobuildCluster[];
  clusterHighlight: number | null;
  colorByCluster: boolean;
  selectedPick: number | null;
  onReplacePick: (inId: number) => void;
}) {
  const hovered = useStudioHover((state) => state.hovered);
  const setHovered = useStudioHover((state) => state.setHovered);
  const [view, setView] = useState<View>(HOME);
  const [zoneHover, setZoneHover] = useState<number | null>(null);
  // The large hover preview follows the cursor by writing its style straight
  // to the DOM: state only tracks entering and leaving.
  const [inside, setInside] = useState(false);
  const cursorRef = useRef<Cursor>({ x: 0, y: 0 });
  const previewRef = useRef<HTMLDivElement | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [pixels, setPixels] = useState({ width: 0, height: 0, ratio: 1 });
  const images = useRef(new Map<number, HTMLImageElement>());
  const [loadedImages, setLoadedImages] = useState(0);
  const drag = useRef<{ px: number; py: number; view: View } | null>(null);
  const panned = useRef(false);

  const { width: W, height: H } = map;
  const { zoom, tx, ty } = view;
  const replaceMode = selectedPick != null;
  const points = useMemo(() => flattenPoints(map), [map]);
  const heat = useMemo(
    () => densityGrid(points, W, H, HEAT_COLUMNS, HEAT_ROWS),
    [points, W, H],
  );

  const pointerToView = (clientX: number, clientY: number) => {
    const rect = svgRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0 || rect.height <= 0) {
      return { mx: W / 2, my: H / 2 };
    }
    return {
      mx: ((clientX - rect.left) / rect.width) * W,
      my: ((clientY - rect.top) / rect.height) * H,
    };
  };
  const zoomAt = (factor: number, mx: number, my: number) =>
    setView((current) => zoomed(current, factor, mx, my));

  // A native, non-passive wheel listener so preventDefault stops the page
  // scrolling while the map zooms, anchored on the cursor.
  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return undefined;
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      const { mx, my } = pointerToView(event.clientX, event.clientY);
      zoomAt(event.deltaY < 0 ? WHEEL_IN : WHEEL_OUT, mx, my);
    };
    svg.addEventListener("wheel", onWheel, { passive: false });
    return () => svg.removeEventListener("wheel", onWheel);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [W, H]);

  // The canvas holds one pixel per screen pixel, whatever the panel's size.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return undefined;
    const measure = () => {
      const ratio = window.devicePixelRatio || 1;
      setPixels({
        width: Math.round(canvas.clientWidth * ratio),
        height: Math.round(canvas.clientHeight * ratio),
        ratio,
      });
    };
    const observer = new ResizeObserver(measure);
    observer.observe(canvas);
    return () => observer.disconnect();
  }, []);

  // The store outlives the map: never reopen on a stale hover.
  useEffect(() => () => setHovered(null), [setHovered]);

  // Before paint, so the points never trail the SVG shapes by a frame.
  useLayoutEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx || !pixels.width || !pixels.height) return;
    if (canvas.width !== pixels.width) canvas.width = pixels.width;
    if (canvas.height !== pixels.height) canvas.height = pixels.height;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.imageSmoothingQuality = "high";
    // Drawn in viewBox units, after the zoom: sizes are constant on screen.
    ctx.scale(pixels.width / W, pixels.height / H);

    const heatMax = Math.max(1, ...heat);
    const cellW = (W / HEAT_COLUMNS) * zoom;
    const cellH = (H / HEAT_ROWS) * zoom;
    ctx.fillStyle = "#3f434e";
    heat.forEach((count, index) => {
      if (!count) return;
      ctx.globalAlpha = 0.05 + 0.3 * (count / heatMax);
      ctx.fillRect(
        (index % HEAT_COLUMNS) * cellW + tx,
        Math.floor(index / HEAT_COLUMNS) * cellH + ty,
        cellW,
        cellH,
      );
    });
    ctx.globalAlpha = 1;

    const { xs, ys, ids } = points;
    const inView = (row: number) => {
      const x = xs[row] * zoom + tx;
      const y = ys[row] * zoom + ty;
      return x > -4 && x < W + 4 && y > -4 && y < H + 4;
    };
    const dot = (row: number, radius: number, fill: string) => {
      ctx.beginPath();
      ctx.arc(
        xs[row] * zoom + tx,
        ys[row] * zoom + ty,
        radius,
        0,
        2 * Math.PI,
      );
      ctx.fillStyle = fill;
      ctx.fill();
    };
    const outline = (stroke: string, lineWidth: number) => {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = lineWidth;
      ctx.stroke();
    };
    const imageOf = (id: number) => {
      const cache = images.current;
      let image = cache.get(id);
      if (!image) {
        image = new Image();
        image.onload = () => setLoadedImages((count) => count + 1);
        image.src = thumbUrl(id);
      }
      // Re-inserted last: the cache drops the least recently drawn.
      cache.delete(id);
      cache.set(id, image);
      return image;
    };
    const thumb = (row: number, stroke: string, lineWidth: number) => {
      const x = xs[row] * zoom + tx - 5;
      const y = ys[row] * zoom + ty - 3.75;
      const image = imageOf(ids[row]);
      if (image.complete && image.naturalWidth > 0) {
        drawCover(ctx, image, x, y, 10, 7.5);
      }
      ctx.beginPath();
      ctx.roundRect(x, y, 10, 7.5, 1.2);
      outline(stroke, lineWidth);
    };

    const thumbMode = zoom >= THUMB_ZOOM;
    const hoveredRow = hovered == null ? -1 : (points.rowOf.get(hovered) ?? -1);

    // --- grey candidates: cap + stride + LOD ------------------------------
    const visible: number[] = [];
    for (let row = 0; row < points.candidates; row += 1) {
      if (inView(row)) visible.push(row);
    }
    const cap = Math.round(GREY_BASE_CAP * zoom);
    const stride = Math.max(1, Math.ceil(visible.length / cap));
    let shown = visible.filter((_row, index) => index % stride === 0);
    if (thumbMode) shown = shown.slice(0, THUMB_CAP);
    for (const row of shown) {
      if (row === hoveredRow) continue;
      if (thumbMode) {
        ctx.globalAlpha = replaceMode ? 1 : 0.85;
        thumb(row, "#4a4d57", 0.3);
      } else {
        dot(
          row,
          replaceMode ? 1.35 : 1.1,
          replaceMode ? "#565b68" : "#3f434e",
        );
      }
    }
    if (hoveredRow >= 0 && hoveredRow < points.candidates) {
      ctx.globalAlpha = 1;
      if (thumbMode) thumb(hoveredRow, colors.text, 0.6);
      else dot(hoveredRow, 1.9, "#8b8e98");
    }

    // --- picks, then the seeds above everything ---------------------------
    let pickThumbs = 0;
    points.described.forEach((point, index) => {
      const row = points.candidates + index;
      if (point.role !== "pick" || !inView(row)) return;
      const lit =
        clusterHighlight == null || point.cluster === clusterHighlight;
      const fill =
        colorByCluster && point.cluster != null
          ? (clusters[point.cluster]?.color ?? colors.accent)
          : colors.accent;
      ctx.globalAlpha = lit ? 1 : 0.22;
      if (thumbMode) {
        pickThumbs += 1;
        if (pickThumbs <= THUMB_CAP) thumb(row, fill, 0.7);
        return;
      }
      dot(row, row === hoveredRow ? 2.8 : 2, fill);
      if (clusterHighlight != null && lit) outline(colors.text, 0.4);
    });
    ctx.globalAlpha = 1;
    points.described.forEach((point, index) => {
      const row = points.candidates + index;
      if (point.role !== "seed" || !inView(row)) return;
      dot(row, row === hoveredRow ? 3 : 2.4, colors.info);
      outline("#9dc4e8", 0.5);
    });

    const cache = images.current;
    for (const id of cache.keys()) {
      if (cache.size <= IMAGE_CACHE_CAP) break;
      cache.delete(id);
    }
  }, [
    points,
    heat,
    W,
    H,
    zoom,
    tx,
    ty,
    pixels,
    hovered,
    replaceMode,
    clusters,
    clusterHighlight,
    colorByCluster,
    loadedImages,
  ]);

  // --- pointer: hover, pan, click -----------------------------------------
  const hitTest = (clientX: number, clientY: number) => {
    const { mx, my } = pointerToView(clientX, clientY);
    const x = (mx - tx) / zoom;
    const y = (my - ty) / zoom;
    const row = nearestPoint(points, x, y, HIT_RADIUS / zoom);
    if (row >= 0) return { id: points.ids[row], zone: null };
    const zone = map.zones.findIndex(
      (entry) => Math.hypot(entry.x - x, entry.y - y) <= entry.r,
    );
    return { id: null, zone: zone >= 0 ? zone : null };
  };

  const onPointerDown = (event: React.PointerEvent) => {
    panned.current = false;
    if (zoom <= 1 || (event.button !== 0 && event.button !== 1)) return;
    drag.current = { px: event.clientX, py: event.clientY, view };
  };
  const onPointerMove = (event: React.PointerEvent) => {
    cursorRef.current = { x: event.clientX, y: event.clientY };
    if (previewRef.current) {
      const { left, top } = previewPosition(cursorRef.current);
      previewRef.current.style.left = `${left}px`;
      previewRef.current.style.top = `${top}px`;
    }
    setInside(true);
    const start = drag.current;
    if (!start) {
      const hit = hitTest(event.clientX, event.clientY);
      if (hit.id !== hovered) setHovered(hit.id);
      setZoneHover(hit.zone);
      return;
    }
    const dx = event.clientX - start.px;
    const dy = event.clientY - start.py;
    if (Math.hypot(dx, dy) > DRAG_SLOP) panned.current = true;
    const rect = svgRef.current?.getBoundingClientRect();
    if (!panned.current || !rect) return;
    setView({
      zoom: start.view.zoom,
      tx: start.view.tx + (dx / rect.width) * W,
      ty: start.view.ty + (dy / rect.height) * H,
    });
  };
  const endDrag = () => {
    drag.current = null;
  };
  const onPointerLeave = () => {
    endDrag();
    setInside(false);
    setZoneHover(null);
    setHovered(null);
  };
  const onClick = (event: React.MouseEvent) => {
    if (!replaceMode || panned.current) return;
    const { id } = hitTest(event.clientX, event.clientY);
    if (id != null && roleOf(id) !== "pick") onReplacePick(id);
  };
  const onDoubleClick = (event: React.MouseEvent) => {
    const { mx, my } = pointerToView(event.clientX, event.clientY);
    zoomAt(DBLCLICK_IN, mx, my);
  };

  const describedOf = (id: number) =>
    points.described[(points.rowOf.get(id) ?? -1) - points.candidates];
  const roleOf = (id: number) => describedOf(id)?.role ?? "candidate";
  const positionOf = (id: number | null) => {
    const row = id == null ? undefined : points.rowOf.get(id);
    return row === undefined
      ? null
      : { cx: points.xs[row] * zoom + tx, cy: points.ys[row] * zoom + ty };
  };
  const hoveredAt = positionOf(hovered);
  const selectedAt = positionOf(selectedPick);
  const hoveredRole =
    hovered != null && hoveredAt ? roleOf(hovered) : "candidate";
  const swappable = replaceMode && hoveredRole !== "pick";
  const idleCursor = zoom > 1 ? "grab" : "default";

  return (
    <div style={{ position: "relative" }}>
      <canvas ref={canvasRef} style={pointLayer} />
      <svg
        ref={svgRef}
        viewBox={`0 0 ${W} ${H}`}
        style={{
          position: "relative",
          width: "100%",
          display: "block",
          cursor: !hoveredAt
            ? idleCursor
            : swappable
              ? "crosshair"
              : "pointer",
          touchAction: "none",
        }}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={endDrag}
        onPointerLeave={onPointerLeave}
        onClick={onClick}
        onDoubleClick={onDoubleClick}
      >
        {map.zones.map((zone, index) => (
          <circle
            key={`z${index}`}
            cx={zone.x * zoom + tx}
            cy={zone.y * zoom + ty}
            r={zone.r * zoom}
            fill={
              zoneHover === index
                ? "rgba(111,168,220,0.16)"
                : "rgba(111,168,220,0.07)"
            }
            stroke={colors.info}
            strokeWidth={zoneHover === index ? 0.8 : 0.5}
            strokeDasharray="2 2"
          />
        ))}
        {selectedAt && (
          <circle
            {...selectedAt}
            r={3.4}
            fill="none"
            stroke={colors.accent}
            strokeWidth={0.8}
            strokeDasharray="1.6 1.2"
          />
        )}
        {hoveredAt && (
          <circle
            {...hoveredAt}
            r={3.8}
            fill="none"
            stroke={colors.accent}
            strokeWidth={0.7}
          />
        )}
      </svg>

      {hovered != null && hoveredAt && inside && (
        <HoverPreview
          boxRef={previewRef}
          id={hovered}
          name={describedOf(hovered)?.name ?? null}
          role={
            swappable
              ? "candidate — click to swap it in"
              : ROLE_LABEL[hoveredRole]
          }
          roleColor={replaceMode ? colors.accent : colors.textFaint}
          cursor={cursorRef.current}
        />
      )}

      {zoneHover != null && map.zones[zoneHover] && (
        <div style={zoneTip}>
          <div style={{ color: colors.info }}>
            ◌ uncovered · {map.zones[zoneHover].count} candidate(s)
          </div>
          <div style={{ color: colors.textMutedAlt }}>
            {map.zones[zoneHover].top_tags.join(" · ") || "no dominant tag"}
          </div>
          <div style={{ color: colors.textFaint }}>
            {map.zones[zoneHover].why}
          </div>
        </div>
      )}

      <div style={controls}>
        <button
          onClick={() => zoomAt(WHEEL_OUT, W / 2, H / 2)}
          style={zoomButton}
        >
          −
        </button>
        <span style={{ fontSize: 9, color: colors.textFaint, minWidth: 26 }}>
          {Math.round(zoom * 100)}%
        </span>
        <button
          onClick={() => zoomAt(WHEEL_IN, W / 2, H / 2)}
          style={zoomButton}
        >
          +
        </button>
        <button
          onClick={() => setView(HOME)}
          style={zoomButton}
        >
          ⟲
        </button>
      </div>
    </div>
  );
}

const PREVIEW_SIZE = 320;
const PREVIEW_GAP = 18;

interface Cursor {
  x: number;
  y: number;
}

/** Where the preview sits for a cursor position, kept inside the window. */
function previewPosition(cursor: Cursor): { left: number; top: number } {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  let left = cursor.x - PREVIEW_SIZE - PREVIEW_GAP;
  if (left < 8) left = cursor.x + PREVIEW_GAP; // flip to the right near edge
  return {
    left: Math.max(8, Math.min(vw - PREVIEW_SIZE - 8, left)),
    top: Math.max(
      8,
      Math.min(vh - PREVIEW_SIZE - 40, cursor.y - PREVIEW_SIZE / 2),
    ),
  };
}

/**
 * A large image preview of the hovered map point, pinned to the left of the
 * cursor (flips to the right near the left edge) as a fixed overlay so it can
 * spill out of the narrow map panel and stay big and readable.
 */
function HoverPreview({
  boxRef,
  id,
  name,
  role,
  roleColor,
  cursor,
}: {
  boxRef: React.Ref<HTMLDivElement>;
  id: number;
  /** Null for a plain candidate: the map is sent without their names. */
  name: string | null;
  role: string;
  roleColor: string;
  cursor: Cursor;
}) {
  const fetched = useAutobuildMediaName(name == null ? id : null);
  return (
    <div
      ref={boxRef}
      style={{
        ...hoverPreview,
        ...previewPosition(cursor),
        width: PREVIEW_SIZE,
      }}
    >
      <img
        src={thumbUrl(id)}
        alt=""
        style={{
          width: "100%",
          maxHeight: PREVIEW_SIZE,
          objectFit: "contain",
          borderRadius: 6,
          background: colors.app,
          display: "block",
        }}
      />
      <div style={{ color: colors.text, fontSize: 11, marginTop: 5 }}>
        {name ?? fetched.data?.name ?? "…"}
      </div>
      <div style={{ color: roleColor, fontSize: 10 }}>{role}</div>
    </div>
  );
}

const pointLayer = {
  position: "absolute",
  inset: 0,
  width: "100%",
  height: "100%",
} as const;

const hoverPreview = {
  position: "fixed",
  zIndex: 999,
  padding: 6,
  borderRadius: 8,
  background: "rgba(15,16,19,0.96)",
  border: `1px solid ${colors.borderHover}`,
  boxShadow: "0 12px 40px rgba(0,0,0,0.6)",
  fontFamily: "monospace",
  pointerEvents: "none",
} as const;

const zoneTip = {
  position: "absolute",
  top: 4,
  left: 4,
  maxWidth: 180,
  padding: "5px 7px",
  borderRadius: 6,
  background: "rgba(15,16,19,0.94)",
  border: "1px solid #2f4860",
  fontSize: 9,
  lineHeight: 1.4,
  pointerEvents: "none",
  zIndex: 3,
} as const;

const controls = {
  position: "absolute",
  top: 4,
  right: 4,
  display: "flex",
  alignItems: "center",
  gap: 3,
} as const;

const zoomButton = {
  width: 18,
  height: 18,
  borderRadius: 4,
  border: `1px solid ${colors.borderControl}`,
  background: "rgba(15,16,19,0.7)",
  color: colors.textMuted,
  fontSize: 11,
  cursor: "pointer",
  display: "flex",
  alignItems: "center",
  justifyContent: "center",
  padding: 0,
} as const;
