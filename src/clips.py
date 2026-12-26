"""Virtual video clips: a trimmed, cropped segment of a video media.

A clip is the video counterpart of a crop (see :mod:`src.crops`), and follows
the same *non-destructive alias* idea: the database holds a ``media`` row
whose ``parent_media_id`` points at the source video, whose ``crop_rect``
records the rectangle and whose ``clip_range`` records the in/out times. No
file is created anywhere.

Where a crop *materializes* its pixels into a PNG cache the first time an
engine asks for a path, a clip stays **strictly virtual**: nothing is
re-encoded until the dataset is deployed, and ffmpeg then renders the segment
straight into the deploy folder (:func:`render_argv`). The consequence is
that a clip's effective file is its *parent's* file — the bytes containing
the segment — and the few engines that must see only the segment (the
captioner sampling frames, the deploy copier) read its bounds from here.

Identity works exactly like a crop's: :func:`clip_sha256` digests the
parent's hash with everything that changes the rendered pixels (range,
rectangle, target fps, audio flag), so re-editing a clip re-hashes it and the
stale deployed file is pruned rather than silently reused.

Frame math is the load-bearing part. A video training sample is only valid at
certain frame counts — ``step * n + base``: ``4n+1`` for Wan, ``8n+1`` for
LTX, ``17n+5`` for a trainer that wants it — counted against a *target* fps
that is usually not the source fps. Every edit therefore snaps the segment
onto that grid — see :func:`snap_range`.
"""

import json
import logging
import math
import os
import shutil
import subprocess
from pathlib import Path

from src import crops

logger = logging.getLogger(__name__)

# The clip range's keys, in the order they are hashed (see clip_sha256).
RANGE_KEYS = ("start", "end")

# Shortest clip, in seconds. A segment dragged to nothing stays renderable.
MIN_DURATION = 0.04

# Bounds a target fps is clamped to. The low end keeps one frame per 10 s
# meaningful; the high end covers 240 fps sources.
MIN_TARGET_FPS = 0.1
MAX_TARGET_FPS = 240.0

# Largest ``step`` or ``base`` a frame rule may carry. Generous on purpose:
# it only keeps a typo (``170000``) from stretching a clip to hours.
MAX_RULE_TERM = 4096

# The training profiles. ``mod`` and ``base`` are the frame rule (valid counts
# are ``mod * n + base``), ``short_side`` the deploy resolution of the smaller
# side and ``frames`` the profile's canonical segment length.
PROFILES = {
    "wan": {"fps": 16.0, "mod": 4, "base": 1, "short_side": 480, "frames": 81},
    "ltx": {
        "fps": 24.0,
        "mod": 8,
        "base": 1,
        "short_side": 512,
        "frames": 121,
    },
    # The free profile: the fps *and* the frame rule are whatever the user
    # typed (see :func:`frame_rule`); ``1n+1`` — any count — until then. Kept
    # as a profile so callers never special-case a missing one.
    "custom": {
        "fps": 16.0,
        "mod": 1,
        "base": 1,
        "short_side": 512,
        "frames": 49,
    },
}
DEFAULT_MODE = "wan"

# Seconds decoded before the in point when seeking. Input seeking is
# keyframe-accurate only, so ffmpeg is asked to start a little early and the
# exact cut is made by the ``trim`` filter (see render_argv).
SEEK_PRE_ROLL = 5.0

# How long a probe or a waveform extraction may take before being abandoned.
PROBE_TIMEOUT = 30.0
WAVEFORM_TIMEOUT = 120.0

# Default number of bars a waveform is reduced to (the editor's timeline).
WAVEFORM_BUCKETS = 220


def profile(mode) -> dict:
    """Return the :data:`PROFILES` entry of a mode, defaulting to Wan."""
    return PROFILES.get(str(mode or "").lower(), PROFILES[DEFAULT_MODE])


def normalize_mode(mode) -> str:
    """Return a known profile key, defaulting to :data:`DEFAULT_MODE`."""
    key = str(mode or "").lower()
    return key if key in PROFILES else DEFAULT_MODE


def normalize_fps(value, default: float = 16.0) -> float:
    """Return a target fps clamped to the supported range.

    Unparsable values fall back to ``default``; the result is rounded to
    three decimals so a fps typed as ``23.976`` survives a round-trip through
    the database without drifting the frame grid.
    """
    try:
        fps = float(value)
    except (TypeError, ValueError):
        fps = float(default)
    if not math.isfinite(fps) or fps <= 0:
        fps = float(default)
    return round(min(MAX_TARGET_FPS, max(MIN_TARGET_FPS, fps)), 3)


def frame_mod(mode) -> int:
    """Return the frame rule modulus of a mode (4 Wan, 8 LTX, 1 custom)."""
    return int(profile(mode)["mod"])


def normalize_rule(mod, base, default: tuple = (1, 1)) -> tuple:
    """Return a ``(mod, base)`` frame rule clamped to whole, positive terms.

    Valid frame counts are ``mod * n + base``. Both terms are integers of at
    least one (a clip has a frame, so the smallest count, ``base``, is never
    zero); an unreadable term falls back to its ``default``.
    """
    terms = []
    for value, fallback in zip((mod, base), default):
        try:
            term = int(round(float(value)))
        except (TypeError, ValueError, OverflowError):
            term = fallback
        terms.append(min(MAX_RULE_TERM, max(1, term)))
    return terms[0], terms[1]


def frame_rule(mode, mod=None, base=None) -> tuple:
    """Return the ``(mod, base)`` frame rule of a mode.

    Wan and LTX carry a fixed rule. Custom takes the one it is given — the
    ``17n+5`` a trainer asks for — and is free (``1n+1``) without one.
    """
    key = normalize_mode(mode)
    if key == "custom":
        return normalize_rule(mod, base)
    preset = PROFILES[key]
    return int(preset["mod"]), int(preset["base"])


def mode_of_fps(fps) -> str:
    """Return the profile a target frame rate belongs to.

    A clip is cut at one rate and keeps it; the rate is therefore what says
    which training format it *is* — 16 fps is a Wan sample, 24 fps an LTX one,
    anything else custom. Resolving the profile from the clip itself rather
    than from its source video's current setting is what keeps a segment
    self-contained: re-pointing the video at another profile seeds the next
    segment, it does not silently half-convert the ones already cut.
    """
    target = normalize_fps(fps)
    for key, preset in PROFILES.items():
        if key != "custom" and abs(preset["fps"] - target) < 0.01:
            return key
    return "custom"


def valid_frames(count, mod: int = 4, base: int = 1) -> int:
    """Return the valid frame count nearest to ``count`` for a rule.

    Valid counts are ``mod * n + base`` and are unbounded upwards: a
    one-second clip and a two-hour one are equally legal as long as they land
    on the grid. The result is never below the first valid count (``base``).
    """
    mod, base = normalize_rule(mod, base)
    try:
        wanted = float(count)
    except (TypeError, ValueError):
        wanted = float(base)
    steps = max(0, int(round((wanted - base) / mod)))
    return steps * mod + base


def frames_between(start: float, end: float, fps: float) -> int:
    """Return how many target-fps frames a time range spans."""
    return max(1, int(round((float(end) - float(start)) * float(fps))))


def duration_for(frames: int, fps: float) -> float:
    """Return the seconds a frame count occupies at a target fps."""
    return max(1, int(frames)) / float(fps)


def is_whole_second(frames: int, fps: float) -> bool:
    """Return whether a frame count is a whole number of seconds plus one.

    The editor paints the counter green on ``fps * n + 1`` — a segment that
    lands on a round second — and red otherwise. Purely informational: an
    off-second count is still valid as long as it is on the ``mod`` grid.
    """
    fps_int = int(round(float(fps)))
    if fps_int <= 0:
        return False
    return (int(frames) - 1) % fps_int == 0


def snap_range(
    start,
    end,
    fps: float,
    mod: int = 4,
    anchor: str = "end",
    duration=None,
    base: int = 1,
) -> dict:
    """Return a time range snapped onto the valid frame grid.

    One bound is held fixed (``anchor``) and the other is moved to the
    nearest position giving a valid frame count, so dragging a handle, typing
    a timecode or stepping the frame counter all keep the segment legal. The
    held bound is placed on the exact target frame it names: it is the one
    the user pointed at, and only the free bound may slide.

    Parameters
    ----------
    start : float
        The requested in point, in seconds.
    end : float
        The requested out point, in seconds.
    fps : float
        The *target* fps the frame grid is counted in — never the source fps.
    mod : int, optional
        The frame rule modulus (see :func:`valid_frames`).
    anchor : str, optional
        ``"end"`` (default) keeps the in point and moves the out point;
        ``"start"`` keeps the out point and moves the in point — the bound the
        user is *not* dragging is the one that moves.
    duration : float, optional
        The source duration. When given, the snapped range is kept inside it,
        shrinking by whole valid steps, then sliding back when even the
        shortest valid count would spill past the end.
    base : int, optional
        The frame rule offset: valid counts are ``mod * n + base``.

    Returns
    -------
    dict
        ``{"start": float, "end": float}``, both rounded to milliseconds.
    """
    fps = normalize_fps(fps)
    mod, base = normalize_rule(mod, base)
    limit = _clean_duration(duration)
    begin, finish = _ordered_bounds(start, end, limit)
    if anchor == "start":
        finish = _on_grid(finish, fps)
        if limit is not None:
            finish = min(finish, limit)
    else:
        begin = max(0.0, _on_grid(begin, fps))
    frames = valid_frames(frames_between(begin, finish, fps), mod, base)
    span = duration_for(frames, fps)
    if anchor == "start":
        begin = finish - span
        if begin < 0:
            frames = _fit_frames(finish, fps, mod, base)
            begin = max(0.0, finish - duration_for(frames, fps))
    else:
        finish = begin + span
        if limit is not None and finish > limit:
            frames = _fit_frames(limit - begin, fps, mod, base)
            begin, finish = _slide_inside(
                begin, duration_for(frames, fps), limit, fps
            )
    return {"start": round(max(0.0, begin), 3), "end": round(finish, 3)}


def _on_grid(value: float, fps: float) -> float:
    """Return ``value`` snapped to the nearest whole target-fps frame.

    Halves go up, matching the front end's ``Math.round`` so the editor and
    the stored range can never land a frame apart.
    """
    return math.floor(value * fps + 0.5) / fps


def _slide_inside(begin: float, span: float, limit: float, fps: float):
    """Return ``(begin, finish)`` moved back until ``span`` ends by ``limit``.

    The shortest count of a ``17n+5`` rule may not fit after the in point.
    Only a source shorter than that count cuts the segment itself.
    """
    if begin + span > limit:
        last_frame = math.floor((limit - span) * fps + 1e-6)
        begin = max(0.0, last_frame / fps)
    return begin, min(begin + span, limit)


def _fit_frames(span: float, fps: float, mod: int, base: int) -> int:
    """Return the largest valid frame count fitting in ``span`` seconds."""
    steps = int(math.floor((span * fps - base) / mod))
    return max(0, steps) * mod + base


def _clean_duration(duration):
    """Return a usable source duration, or None when unknown."""
    try:
        value = float(duration)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _ordered_bounds(start, end, limit):
    """Return the two bounds ordered, positive and inside ``limit``."""
    try:
        begin, finish = float(start), float(end)
    except (TypeError, ValueError):
        begin, finish = 0.0, MIN_DURATION
    if finish < begin:
        begin, finish = finish, begin
    begin = max(0.0, begin)
    finish = max(begin + MIN_DURATION, finish)
    if limit is not None:
        begin = min(begin, max(0.0, limit - MIN_DURATION))
        finish = min(finish, limit)
    return begin, finish


def normalize_range(rng, duration=None) -> dict:
    """Return a ``{"start", "end"}`` range clamped inside the source.

    Unlike :func:`snap_range` this does no frame snapping: it is the storage
    guard, applied to whatever a caller hands in.
    """
    values = {}
    for key, fallback in zip(RANGE_KEYS, (0.0, MIN_DURATION)):
        try:
            values[key] = float((rng or {}).get(key, fallback))
        except (TypeError, ValueError):
            values[key] = fallback
    begin, finish = _ordered_bounds(
        values["start"], values["end"], _clean_duration(duration)
    )
    return {"start": round(begin, 3), "end": round(finish, 3)}


def range_to_json(rng) -> str:
    """Serialize a normalized range for the ``media.clip_range`` column."""
    span = normalize_range(rng)
    return json.dumps({key: round(span[key], 3) for key in RANGE_KEYS})


def range_from_json(raw):
    """Return the range stored in ``media.clip_range``, or None.

    A row with no ``clip_range`` (an ordinary media or an image crop) or an
    unreadable one yields ``None``, which every caller reads as "not a clip".
    """
    if not raw:
        return None
    try:
        return normalize_range(json.loads(raw))
    except (TypeError, ValueError):
        return None


def clip_sha256(parent_sha256: str, rng, rect, fps: float, mute) -> str:
    """Return a clip's synthetic content hash.

    Everything that changes the rendered segment takes part: the parent, the
    time range, the rectangle, the target fps and the audio flag. Like a
    crop's hash it *is* the clip's content identity — deploy stem, media
    uniqueness — so two identical segments of the same video collapse onto one
    row, and re-editing one invalidates its deployed file.
    """
    span = normalize_range(rng)
    box = crops.normalize_rect(rect)
    payload = "|".join(
        [f"clip:{parent_sha256}"]
        + [f"{key}={span[key]:.3f}" for key in RANGE_KEYS]
        + [f"{key}={box[key]:.4f}" for key in crops.RECT_KEYS]
        + [f"fps={normalize_fps(fps):.3f}", f"mute={int(bool(mute))}"]
    )
    return _sha256_hex(payload)


def _sha256_hex(payload: str) -> str:
    """Return the hex digest of a payload string."""
    # pylint: disable=import-outside-toplevel  # Only needed for the digest.
    import hashlib

    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def deploy_size(width: int, height: int, short_side: int) -> tuple:
    """Return the ``(width, height)`` a clip deploys to, both even.

    The smaller side is scaled to ``short_side`` and the aspect ratio is kept.
    h264 refuses odd dimensions in 4:2:0, so each side is rounded to the
    nearest even number (never below 2). ``short_side`` at or below zero means
    "do not resize" and hands the source size back, evened.
    """
    width, height = max(1, int(width)), max(1, int(height))
    if short_side and short_side > 0:
        scale = float(short_side) / float(min(width, height))
        width, height = round(width * scale), round(height * scale)
    return _even(width), _even(height)


def _even(value: int) -> int:
    """Return a dimension rounded to the nearest even number, at least 2."""
    return max(2, int(value) - (int(value) % 2))


def ffmpeg_dir() -> str:
    """Return the configured ffmpeg folder, or "" when unset (a hook).

    Kept as a function so the settings import stays lazy — :mod:`src.clips` is
    imported by the repository, which must not pull the settings layer in.
    """
    # pylint: disable=import-outside-toplevel  # See the docstring.
    from src import settings

    return settings.get_ffmpeg_dir()


def binary(name: str = "ffmpeg"):
    """Return the path of an ffmpeg-suite binary, or None when absent.

    The configured folder wins over the ``PATH`` lookup, so a machine with an
    old system-wide ffmpeg can be pointed at a specific build from Settings.
    """
    configured = str(ffmpeg_dir() or "").strip()
    if configured:
        for candidate in (
            Path(configured) / name,
            Path(configured) / f"{name}.exe",
        ):
            if candidate.is_file():
                return str(candidate)
    return shutil.which(name)


def has_ffmpeg() -> bool:
    """Return whether both ffmpeg and ffprobe are available.

    Video aliases need the pair: ffprobe to read a source's timing, ffmpeg to
    render the segment at deploy. The UI hides the feature when this is false
    rather than failing at deploy time.
    """
    return bool(binary("ffmpeg") and binary("ffprobe"))


def probe(source_path) -> dict:
    """Return a video's ``{duration, fps, width, height, has_audio}``.

    Read with ffprobe when it is available, and with OpenCV otherwise (which
    knows nothing about audio, reported as ``False``). Values that could not
    be read come back as ``0`` / ``0.0`` — the caller decides whether an
    unknown duration is fatal.
    """
    info = _probe_ffprobe(source_path)
    if info is not None:
        return info
    return _probe_cv2(source_path)


def _probe_ffprobe(source_path):
    """Return ffprobe's view of a video, or None when it cannot be used."""
    exe = binary("ffprobe")
    if not exe or not source_path or not os.path.exists(source_path):
        return None
    argv = [
        exe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(source_path),
    ]
    try:
        completed = subprocess.run(
            argv,
            capture_output=True,
            check=True,
            timeout=PROBE_TIMEOUT,
            text=True,
        )
        payload = json.loads(completed.stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        logger.warning("ffprobe failed on %s: %s", source_path, exc)
        return None
    return _read_streams(payload)


def _read_streams(payload: dict) -> dict:
    """Return the probe dict built from an ffprobe JSON payload."""
    streams = payload.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), {})
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    duration = video.get("duration") or (payload.get("format") or {}).get(
        "duration"
    )
    width, height = _display_size(video)
    return {
        "duration": _as_float(duration),
        "fps": _ratio(video.get("avg_frame_rate"))
        or _ratio(video.get("r_frame_rate")),
        "width": width,
        "height": height,
        "has_audio": has_audio,
    }


def _display_size(video: dict) -> tuple:
    """Return a video stream's on-screen ``(width, height)`` in pixels.

    ffprobe reports the *coded* frame, but what a player — and the editor's
    ``<video>`` element — shows is that frame once its sample aspect ratio
    has been applied and its rotation metadata honoured. A phone clip coded
    ``1920x1080`` with a 90° rotation is displayed ``1080x1920``, and framing
    a crop against the coded pair would stretch the picture and deploy the
    wrong resolution. ffmpeg auto-rotates on decode and OpenCV's capture
    auto-orients, so the whole pipeline already works in display space.
    """
    width = int(video.get("width") or 0)
    height = int(video.get("height") or 0)
    sar = _pair(video.get("sample_aspect_ratio"))
    if sar > 0 and width:
        width = max(1, round(width * sar))
    if _rotation(video) % 180 == 90:
        width, height = height, width
    return width, height


def _rotation(video: dict) -> int:
    """Return a video stream's display rotation in degrees, or ``0``.

    Modern ffprobe exposes it as a ``displaymatrix`` side datum (negative for
    a clockwise turn); older containers only carry a ``rotate`` tag.
    """
    value = (video.get("tags") or {}).get("rotate")
    for side in video.get("side_data_list") or []:
        if "rotation" in side:
            value = side["rotation"]
            break
    try:
        return round(float(value)) % 360
    except (TypeError, ValueError):
        return 0


def _pair(value) -> float:
    """Return an ffprobe ``"num:den"`` ratio as a float, or 0.0."""
    if not value:
        return 0.0
    num, _, den = str(value).partition(":")
    return _ratio(f"{num}/{den}") if den else 0.0


def _probe_cv2(source_path) -> dict:
    """Return OpenCV's view of a video (no audio knowledge)."""
    empty = {
        "duration": 0.0,
        "fps": 0.0,
        "width": 0,
        "height": 0,
        "has_audio": False,
    }
    if not source_path or not os.path.exists(source_path):
        return empty
    # pylint: disable=import-outside-toplevel  # cv2 is a heavy import.
    import cv2

    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        return empty
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        total = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        return {
            "duration": round(total / fps, 3) if fps > 0 else 0.0,
            "fps": round(fps, 3),
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
            "has_audio": False,
        }
    finally:
        capture.release()


def _as_float(value) -> float:
    """Return a probe value as a positive float, or 0.0."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return round(number, 3) if math.isfinite(number) and number > 0 else 0.0


def _ratio(value) -> float:
    """Return an ffprobe ``"num/den"`` frame rate as a float, or 0.0."""
    if not value:
        return 0.0
    text = str(value)
    if "/" not in text:
        return _as_float(text)
    num, _, den = text.partition("/")
    try:
        divisor = float(den)
        return round(float(num) / divisor, 3) if divisor else 0.0
    except (TypeError, ValueError):
        return 0.0


def decimations(source_fps: float, minimum: float = 4.0) -> list:
    """Return the clean integer decimations of a source frame rate.

    ``30 fps`` yields ``[(30, 1), (15, 2), (10, 3), (6, 5), (5, 6)]`` — each
    a ``(fps, divisor)`` pair reachable by dropping whole frames, which is the
    only resampling that introduces no timing error. Rates below ``minimum``
    are dropped: they make unusable training clips.
    """
    fps = _as_float(source_fps)
    if fps <= 0:
        return []
    rounded = int(round(fps))
    if abs(fps - rounded) > 0.05 or rounded <= 0:
        return [(round(fps, 3), 1)]
    pairs = []
    for divisor in range(1, rounded + 1):
        if rounded % divisor:
            continue
        target = rounded // divisor
        if target >= minimum:
            pairs.append((float(target), divisor))
    return pairs


def resample_kind(source_fps: float, target_fps: float) -> str:
    """Return how a target fps relates to the source: the editor's warning.

    ``"exact"`` a clean decimation (or the source rate itself), ``"resample"``
    a rate that needs frames duplicated or dropped unevenly, ``"upsample"`` a
    rate above the source — the one case that invents motion.
    """
    source, target = _as_float(source_fps), _as_float(target_fps)
    if source <= 0 or target <= 0:
        return "resample"
    if target > source + 0.01:
        return "upsample"
    if any(abs(target - fps) < 0.01 for fps, _ in decimations(source, 0.1)):
        return "exact"
    return "resample"


def cut_anchor(start: float, source_fps: float) -> float:
    """Return the ``trim`` start that keeps the frame *containing* ``start``.

    The editor and ffmpeg disagree by default, and the disagreement is a whole
    source frame. Seeking a ``<video>`` element to ``t`` shows the last frame
    whose timestamp is at or before ``t`` (the one on screen at that instant);
    ``trim=start=t`` keeps the first frame whose timestamp is at or *after*
    ``t``. The two coincide only when ``t`` lands exactly on a source frame —
    for a 16 fps target on a 30 fps source, one cut position in eight.

    Anchoring the trim on the frame the user is actually looking at removes
    the discrepancy: the start is pulled back to that frame, minus half a
    frame so the ``%.3f`` the command is formatted with can round either way
    without dropping it. Returns ``start`` unchanged when the source frame
    rate is unknown — there is then no grid to align to (a variable-frame-rate
    source included).
    """
    if not source_fps or source_fps <= 0:
        return max(0.0, start)
    index = math.floor(start * source_fps + 1e-6)
    return max(0.0, (index - 0.5) / source_fps)


def audio_window(anchor: float, source_fps: float, duration: float) -> tuple:
    """Return the ``(start, end)`` the audio must be cut on, in source time.

    The audio needs its own cut, and it cannot be the video's. The video is
    trimmed from :func:`cut_anchor` — half a source frame *before* the frame
    the editor was showing — so the sound starts on that frame's own
    timestamp instead, and lasts exactly as long as the ``-frames:v`` output.

    Without this window the muxed audio is simply whatever the pre-roll seek
    happened to decode: it would lead the picture by :data:`SEEK_PRE_ROLL`
    seconds, at the same length, so the sample sounds like a different moment
    of the take while looking perfectly cut.
    """
    start = anchor
    if source_fps and source_fps > 0:
        start = anchor + 0.5 / source_fps
    return max(0.0, start), max(0.0, start) + duration


def _scale_filter(width: int, height: int) -> str:
    """Return the ffmpeg filter resizing a video to exactly these pixels.

    ``scale`` alone keeps the *display* ratio: rounding a side leaves pixels
    that are not quite square (640:639), and a player — or :func:`probe` —
    then reads 427x240 off a 426x240 file. ``setsar=1`` squares them.
    """
    return f"scale={width}:{height}:flags=lanczos,setsar=1"


def render_argv(
    source_path,
    dest,
    spec: dict,
    source_info=None,
) -> list:
    """Return the ffmpeg command rendering a clip segment to ``dest``.

    ``spec`` carries the clip: ``range`` (in/out seconds), ``rect`` (the
    rectangle in percentages), ``fps`` (target), ``mute`` and an optional
    ``short_side`` deploy resolution.

    Three details make the output frame-exact, which the whole feature depends
    on. The seek is done *before* the input (fast on an hours-long source) but
    only to a rough pre-roll point, with ``-copyts`` keeping the original
    timestamps so the ``trim`` filter can make the real cut in source time.
    The cut itself starts on the frame the editor was *showing* at the in
    point (see :func:`cut_anchor`), not on the first frame after it. And
    ``-frames:v`` caps the output at exactly the frame count the segment was
    snapped to, so a rounding wobble in the ``fps`` filter can never produce
    an invalid ``4n+1`` sample.

    ``source_info`` is the source's :func:`probe` dict (or a plain
    ``(width, height)`` pair, in which case the frame rate is probed); it is
    probed entirely when omitted.
    """
    span = normalize_range(spec.get("range"))
    fps = normalize_fps(spec.get("fps"))
    frames = frames_between(span["start"], span["end"], fps)
    width, height, source_fps = _source_geometry(source_path, source_info)
    left, top, right, bottom = crops.pixel_rect(
        width, height, spec.get("rect")
    )
    anchor = cut_anchor(span["start"], source_fps)
    filters = [
        f"trim=start={anchor:.3f}:end={anchor + (frames + 1) / fps:.3f}",
        "setpts=PTS-STARTPTS",
        f"crop={right - left}:{bottom - top}:{left}:{top}",
        f"fps={fps}",
    ]
    out_size = deploy_size(
        right - left, bottom - top, int(spec.get("short_side") or 0)
    )
    if out_size != (right - left, bottom - top):
        filters.append(_scale_filter(*out_size))
    return _argv(
        source_path,
        dest,
        anchor,
        filters,
        frames,
        spec,
        audio_window(anchor, source_fps, frames / fps),
    )


def _source_geometry(source_path, source_info) -> tuple:
    """Return the source's ``(width, height, fps)`` from a hint or a probe."""
    if isinstance(source_info, dict):
        return (
            source_info.get("width") or 854,
            source_info.get("height") or 480,
            source_info.get("fps") or 0.0,
        )
    info = probe(source_path)
    if source_info:
        return source_info[0], source_info[1], info["fps"]
    return (info["width"] or 854, info["height"] or 480, info["fps"])


def _argv(
    source_path, dest, anchor, filters, frames: int, spec: dict, audio: tuple
) -> list:
    """Return the full ffmpeg argv around a built filter chain.

    ``audio`` is the :func:`audio_window` the sound is cut on — in source
    time, like the video's ``trim``, which ``-copyts`` is what makes possible.
    """
    seek = max(0.0, anchor - SEEK_PRE_ROLL)
    argv = [
        binary("ffmpeg") or "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-y",
        "-ss",
        f"{seek:.3f}",
        "-copyts",
        "-i",
        str(source_path),
        "-vf",
        ",".join(filters),
        "-frames:v",
        str(frames),
        "-c:v",
        "libx264",
        # Visually lossless intermediate: the deploy folder feeds a trainer,
        # so the segment must not add compression artifacts of its own.
        "-crf",
        "0",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
    ]
    if spec.get("mute"):
        argv.append("-an")
    else:
        argv += [
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-af",
            f"atrim=start={audio[0]:.3f}:end={audio[1]:.3f},"
            "asetpts=N/SR/TB",
        ]
    return argv + ["-movflags", "+faststart", str(dest)]


def transcode_argv(source_path, dest, size) -> list:
    """Return the ffmpeg command re-encoding a whole video at ``size``.

    The plain-video counterpart of :func:`render_argv`: no trim, no crop, the
    source's own frame rate and its audio kept — only the resolution changes,
    so a video deploys under the dataset's resize target like an image does.
    ``size`` is the exact ``(width, height)`` to write, resolved by the caller
    against the same downscale-only rule images follow. Lossless, for the same
    reason a crop is: the deploy folder feeds a trainer, not a player.
    """
    return [
        binary("ffmpeg") or "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-y",
        "-i",
        str(source_path),
        "-vf",
        _scale_filter(*size),
        "-c:v",
        "libx264",
        "-crf",
        "0",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        str(dest),
    ]


def transcode(source_path, dest, size):
    """Re-encode a whole video at ``size``; return the file, or None."""
    return _run(transcode_argv(source_path, dest, size), dest)


def segment_frame(source_path, spec: dict):
    """Return a clip's first frame, cropped, as a PIL image or None.

    What a clip actually *looks* like: its thumbnail, its perceptual identity
    and anything else that wants one still of it must see the segment's own
    pixels, not the first frame of the whole source.
    """
    span = normalize_range(spec.get("range"))
    frame = frame_at(source_path, span["start"])
    if frame is None:
        return None
    left, top, right, bottom = crops.pixel_rect(
        frame.width, frame.height, spec.get("rect")
    )
    return frame.crop((left, top, right, bottom))


def render(source_path, dest, spec: dict, source_size=None):
    """Render a clip's segment to ``dest``; return it, or None on failure.

    Used by the deploy copier — a clip is the only media whose deployed file
    is produced rather than copied. Errors are logged and swallowed: a deploy
    reports the clip as not written rather than aborting the dataset.
    """
    return _run(render_argv(source_path, dest, spec, source_size), dest)


def _run(argv: list, dest):
    """Run an ffmpeg command writing ``dest``; return it, or None on failure.

    A missing binary, a crash or an empty output are all "this media was not
    written": a deploy reports the count rather than aborting the dataset over
    one unreadable source.
    """
    if not binary("ffmpeg"):
        logger.warning("ffmpeg is not available: cannot render a video")
        return None
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(argv, capture_output=True, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("ffmpeg failed writing %s: %s", dest.name, exc)
        return None
    return dest if dest.is_file() else None


def waveform(source_path, buckets: int = WAVEFORM_BUCKETS) -> list:
    """Return a video's audio envelope as ``buckets`` values in ``[0, 1]``.

    Decoded once per media (the caller caches it): the editor's timeline
    paints these bars whatever window it is zoomed on. An empty list means no
    audio track, no ffmpeg, or an unreadable stream — the timeline then simply
    draws no waveform.
    """
    exe = binary("ffmpeg")
    if not exe or not source_path or not os.path.exists(source_path):
        return []
    argv = [
        exe,
        "-hide_banner",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(source_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "1000",
        "-f",
        "s16le",
        "-",
    ]
    try:
        completed = subprocess.run(
            argv, capture_output=True, check=True, timeout=WAVEFORM_TIMEOUT
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.info("no waveform for %s: %s", source_path, exc)
        return []
    return _envelope(completed.stdout, buckets)


def _envelope(raw: bytes, buckets: int) -> list:
    """Return ``buckets`` peak values in ``[0, 1]`` from 16-bit mono PCM."""
    # pylint: disable=import-outside-toplevel  # Only needed here.
    import array

    samples = array.array("h")
    samples.frombytes(raw[: len(raw) - (len(raw) % 2)])
    buckets = max(1, int(buckets))
    if not samples:
        return []
    size = max(1, len(samples) // buckets)
    peaks = [
        max(abs(value) for value in samples[index : index + size]) / 32768.0
        for index in range(0, len(samples), size)
    ][:buckets]
    ceiling = max(peaks) or 1.0
    return [round(peak / ceiling, 3) for peak in peaks]


def frame_at(source_path, seconds: float):
    """Return a video frame as a PIL image, or None when unreadable.

    Backs the editor's timeline thumbnails: OpenCV seeks by timestamp, so an
    hours-long source costs the same as a short one and no ffmpeg process is
    spawned per cell.
    """
    if not source_path or not os.path.exists(source_path):
        return None
    # pylint: disable=import-outside-toplevel  # cv2/Pillow are heavy.
    import cv2
    from PIL import Image

    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        return None
    try:
        capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(seconds)) * 1000.0)
        ok, frame = capture.read()
        if not ok or frame is None:
            return None
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
