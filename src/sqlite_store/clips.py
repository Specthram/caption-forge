"""Clip repository: the virtual media rows that alias a video segment.

A clip is a ``media`` row with a ``parent_media_id``, a ``clip_range``, a
``crop_rect`` and a synthetic ``sha256`` derived from all of them (see
:mod:`src.clips`). It owns no file and, unlike a crop, is never materialized
ahead of deploy: this module only creates, re-trims and deletes those rows.

Re-trimming a clip changes the pixels it stands for, so — exactly as with a
crop — every measurement made on the old segment is dropped in the same
transaction (see
:func:`src.sqlite_store.crops.drop_derived_measurements`). Placing a clip in
a dataset and deleting it *are* the crop operations: both aliases behave the
same way towards their parent's entry, so :func:`place_clip` and
:func:`delete_clip` delegate rather than duplicate.

The per-video training profile (Wan / LTX / custom and its target fps) lives
on the *source* video row, not on the clips: it is the setting the editor
opens with, shared by every segment cut out of that video.
"""

from contextlib import closing

from src import clips
from src import crops
from src import db
from src.sqlite_store.base import (
    MEDIA_TYPE_VIDEO,
    _media_type_sql,
    _query_all,
    _query_one,
)
from src.sqlite_store.captions import inherit_captions
from src.sqlite_store.crops import (
    _dataset_ids,
    delete_crop,
    drop_derived_measurements,
    place_crop,
)
from src.sqlite_store.media import effective_file

# A clip always deploys as h264 in an mp4 container, whatever the source is
# muxed in: the segment is re-encoded, never copied.
CLIP_EXTENSION = "mp4"


def get_clip(media_id: int):
    """Return a clip's descriptor, or None when the media is not a clip.

    ``None`` covers an unknown id, an ordinary media and an image crop (a
    parent without a ``clip_range``), so callers can use it as the "is this a
    clip" probe that also hands back the segment.
    """
    row = _query_one(
        "SELECT id, parent_media_id, sha256, crop_rect, crop_ratio, "
        "clip_range, clip_fps, clip_mute, width, height FROM media "
        "WHERE id = ? AND deleted_at IS NULL",
        (media_id,),
    )
    if row is None or not row["parent_media_id"] or not row["clip_range"]:
        return None
    return _clip_dict(row)


def _clip_dict(row) -> dict:
    """Return one clip row as a dict, range and rectangle already parsed."""
    span = clips.range_from_json(row["clip_range"])
    fps = clips.normalize_fps(row["clip_fps"])
    return {
        "id": row["id"],
        "parent_media_id": row["parent_media_id"],
        "sha256": row["sha256"],
        "range": span,
        "fps": fps,
        "mute": bool(row["clip_mute"]),
        "frames": clips.frames_between(span["start"], span["end"], fps),
        "duration": round(span["end"] - span["start"], 3),
        "rect": crops.rect_from_json(row["crop_rect"]),
        "ratio": crops.normalize_ratio(row["crop_ratio"]),
        "width": row["width"],
        "height": row["height"],
    }


def list_clips(parent_media_id: int) -> list:
    """Return every clip of a video, oldest first.

    Backs the Caption panel's "Video alias · segments" list and the Datasets
    panel's reusable-aliases list. Each dict carries ``dataset_ids``: the
    datasets the clip is an entry of (empty when it was created and never
    placed).
    """
    rows = _query_all(
        "SELECT id, parent_media_id, sha256, crop_rect, crop_ratio, "
        "clip_range, clip_fps, clip_mute, width, height FROM media "
        "WHERE parent_media_id = ? AND clip_range IS NOT NULL "
        "AND deleted_at IS NULL ORDER BY id",
        (parent_media_id,),
    )
    items = [_clip_dict(row) for row in rows]
    for item in items:
        item["dataset_ids"] = _dataset_ids(item["id"])
    return items


def source_of(media_id: int) -> int:
    """Return the video a media frames: itself, or the parent of a clip."""
    clip = get_clip(media_id)
    return clip["parent_media_id"] if clip else media_id


def clip_spec(media_id: int):
    """Return everything needed to render a clip, or None on any other media.

    The clip's own definition plus the ``short_side`` ffmpeg must scale to —
    the one thing the row does not store. That resolution comes from the
    profile the clip's *own* target fps belongs to (see
    :func:`src.clips.mode_of_fps`), never from whatever its source video is
    currently pointed at: a segment cut at 16 fps is a Wan sample and deploys
    at 480, whether or not the video has since been switched to LTX. Anything
    else would half-convert an existing clip — new resolution, old frame rate,
    possibly an invalid frame count — and would disagree with the editor,
    which reads the profile off the clip the same way.

    Read by the deploy copier (:mod:`src.deploy`) and by the captioner, which
    samples frames inside the segment rather than over the whole source.
    """
    clip = get_clip(media_id)
    if clip is None:
        return None
    preset = clips.profile(clips.mode_of_fps(clip["fps"]))
    return {
        "range": clip["range"],
        "rect": clip["rect"],
        "fps": clip["fps"],
        "mute": clip["mute"],
        "width": clip["width"],
        "height": clip["height"],
        "frames": clip["frames"],
        "short_side": preset["short_side"],
    }


def clip_specs_bulk(media_ids) -> dict:
    """Return ``{media_id: spec}`` for the clips among ``media_ids``.

    One query for the whole set instead of one per media: a deploy resolves
    every entry of a dataset up front, and most of them are not clips.
    """
    ids = [int(media_id) for media_id in media_ids or ()]
    if not ids:
        return {}
    placeholders = ", ".join("?" for _ in ids)
    rows = _query_all(
        "SELECT id FROM media "
        f"WHERE id IN ({placeholders}) AND clip_range IS NOT NULL "
        "AND deleted_at IS NULL",
        ids,
    )
    return {row["id"]: clip_spec(row["id"]) for row in rows}


def _clip_identity(parent_media_id: int, spec: dict) -> tuple:
    """Return the ``(sha256, width, height)`` a clip of ``spec`` would carry.

    The size is the *cropped source* size in pixels — what the segment holds
    before the deploy resize, mirroring what a crop row stores.

    Raises
    ------
    ValueError
        When the parent is unknown, is itself an alias, or has no readable
        file (a clip of a missing video has no segment to point at).
    """
    parent = _query_one(
        "SELECT sha256, parent_media_id FROM media "
        "WHERE id = ? AND deleted_at IS NULL",
        (parent_media_id,),
    )
    if parent is None:
        raise ValueError(f"media #{parent_media_id} does not exist")
    if parent["parent_media_id"]:
        raise ValueError("an alias cannot be aliased again")
    source = effective_file(parent_media_id)
    if source is None:
        raise ValueError(f"media #{parent_media_id} has no file on disk")
    info = clips.probe(source)
    left, top, right, bottom = crops.pixel_rect(
        info["width"] or 1, info["height"] or 1, spec["rect"]
    )
    sha256 = clips.clip_sha256(
        parent["sha256"],
        spec["range"],
        spec["rect"],
        spec["fps"],
        spec["mute"],
    )
    return sha256, right - left, bottom - top


def _rule_of(parent_media_id: int, mode=None) -> tuple:
    """Return the ``(mode, mod, base)`` a clip request is snapped against.

    An explicit ``mode`` other than the video's own means that profile's
    stock rule; otherwise the request follows the video's configuration,
    custom frame rule included.
    """
    config = get_video_config(parent_media_id)
    if not mode or clips.normalize_mode(mode) == config["mode"]:
        return config["mode"], config["mod"], config["base"]
    key = clips.normalize_mode(mode)
    return (key, *clips.frame_rule(key))


def _normalize_spec(
    parent_media_id: int, rng, rect, fps, mute, rule: tuple
) -> dict:
    """Return the stored form of a clip request, snapped to the frame grid.

    The range is snapped against the target fps and the ``(mode, mod, base)``
    frame rule before anything is hashed, so a segment can never be stored
    off-grid — whatever the caller sent.
    """
    mode, mod, base = rule
    target = clips.normalize_fps(fps, clips.profile(mode)["fps"])
    duration = _source_duration(parent_media_id)
    span = clips.normalize_range(rng, duration)
    span = clips.snap_range(
        span["start"],
        span["end"],
        target,
        mod,
        duration=duration,
        base=base,
    )
    return {
        "range": span,
        "rect": crops.normalize_rect(rect),
        "fps": target,
        "mute": bool(mute),
    }


def _source_duration(media_id: int):
    """Return a source video's duration in seconds, or None when unknown."""
    source = effective_file(media_id)
    if source is None:
        return None
    return clips.probe(source)["duration"] or None


def create_clip(
    parent_media_id: int,
    rng,
    rect=None,
    fps=None,
    mute: bool = False,
    ratio: str = "free",
    mode: str = None,
) -> int:
    """Create (or reuse) a video alias of ``parent_media_id``.

    Two identical segments of the same video are the same clip: the synthetic
    hash collides and the existing row is returned instead of a duplicate.
    Nothing is rendered — a clip only becomes a file when its dataset is
    deployed.

    Parameters
    ----------
    parent_media_id : int
        The source video. Must be an ordinary media with a readable file.
    rng : dict
        The ``{"start", "end"}`` in/out points in seconds. Snapped onto the
        profile's frame grid before being stored.
    rect : dict, optional
        The crop rectangle in percentages of the source frame; the full frame
        when omitted.
    fps : float, optional
        The target fps. Defaults to the video's configured profile.
    mute : bool, optional
        Whether the audio track is dropped at deploy.
    ratio : str, optional
        The aspect ratio the editor was locked to, restored on re-edit.
    mode : str, optional
        The profile driving the frame rule. Defaults to the video's own.

    Returns
    -------
    int
        The clip's media id.

    Raises
    ------
    ValueError
        When the parent does not exist, is itself an alias, or has no file.
    """
    config = get_video_config(parent_media_id)
    spec = _normalize_spec(
        parent_media_id,
        rng,
        rect,
        fps if fps is not None else config["fps"],
        mute,
        _rule_of(parent_media_id, mode),
    )
    sha256, width, height = _clip_identity(parent_media_id, spec)
    existing = _query_one(
        "SELECT id FROM media WHERE sha256 = ? AND deleted_at IS NULL",
        (sha256,),
    )
    if existing is not None:
        return existing["id"]
    with closing(db.connect()) as conn:
        with conn:
            cursor = conn.execute(
                "INSERT INTO media (sha256, file_extension, width, height, "
                "parent_media_id, crop_rect, crop_ratio, clip_range, "
                "clip_fps, clip_mute) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    sha256,
                    CLIP_EXTENSION,
                    width,
                    height,
                    parent_media_id,
                    crops.rect_to_json(spec["rect"]),
                    crops.normalize_ratio(ratio),
                    clips.range_to_json(spec["range"]),
                    spec["fps"],
                    int(spec["mute"]),
                ),
            )
            return cursor.lastrowid


def update_clip(
    media_id: int,
    rng=None,
    rect=None,
    fps=None,
    mute=None,
    ratio: str = None,
    mode: str = None,
) -> dict:
    """Re-edit a clip; return its refreshed descriptor.

    Every omitted argument keeps the clip's current value, so the editor can
    save a single changed field. Anything that moves the rendered segment
    re-hashes the row and invalidates what was measured on the old one.
    Re-editing onto a segment a sibling clip already occupies is refused: the
    two would be the same media.

    Raises
    ------
    ValueError
        When ``media_id`` is not a clip, its parent has no file, or the new
        segment already belongs to a sibling.
    """
    clip = get_clip(media_id)
    if clip is None:
        raise ValueError(f"media #{media_id} is not a video alias")
    parent_id = clip["parent_media_id"]
    spec = _normalize_spec(
        parent_id,
        rng if rng is not None else clip["range"],
        rect if rect is not None else clip["rect"],
        fps if fps is not None else clip["fps"],
        clip["mute"] if mute is None else mute,
        _rule_of(parent_id, mode),
    )
    sha256, width, height = _clip_identity(parent_id, spec)
    new_ratio = crops.normalize_ratio(
        ratio if ratio is not None else clip["ratio"]
    )
    changed = sha256 != clip["sha256"]
    if changed:
        _refuse_duplicate(sha256)
    _write_clip(media_id, sha256, (width, height), spec, new_ratio, changed)
    return get_clip(media_id)


def _refuse_duplicate(sha256: str) -> None:
    """Raise when another live media already carries this content hash."""
    clash = _query_one(
        "SELECT id FROM media WHERE sha256 = ? AND deleted_at IS NULL",
        (sha256,),
    )
    if clash is not None:
        raise ValueError(
            f"an identical video alias already exists (media #{clash['id']})"
        )


def _write_clip(
    media_id: int, sha256: str, size, spec: dict, ratio: str, changed: bool
) -> None:
    """Write a clip's new definition, dropping stale measurements."""
    with closing(db.connect()) as conn:
        with conn:
            conn.execute(
                "UPDATE media SET sha256 = ?, width = ?, height = ?, "
                "crop_rect = ?, crop_ratio = ?, clip_range = ?, "
                "clip_fps = ?, clip_mute = ?, updated_at = datetime('now') "
                "WHERE id = ?",
                (
                    sha256,
                    size[0],
                    size[1],
                    crops.rect_to_json(spec["rect"]),
                    ratio,
                    clips.range_to_json(spec["range"]),
                    spec["fps"],
                    int(spec["mute"]),
                    media_id,
                ),
            )
            if changed:
                drop_derived_measurements(conn, media_id)


def place_clip(dataset_id: int, clip_id: int, mode: str = "replace") -> dict:
    """Add a clip to a dataset, replacing its source video or beside it.

    Same semantics as :func:`src.sqlite_store.crops.place_crop`, which does
    the work: an alias is an alias whatever it frames. A clip without a
    caption inherits the latest one its video shows in that dataset (see
    :func:`src.sqlite_store.captions.inherit_captions`) — text only, never
    the video's revision tree.
    """
    clip = get_clip(clip_id)
    if clip is None:
        raise ValueError(f"media #{clip_id} is not a video alias")
    result = place_crop(dataset_id, clip_id, mode)
    inherit_captions(clip_id, clip["parent_media_id"], dataset_id)
    return {"clip_id": clip_id, "replaced": result["replaced"]}


def delete_clip(media_id: int) -> dict:
    """Delete a clip, restoring its source video where it stood alone."""
    if get_clip(media_id) is None:
        return {"deleted": False, "restored": []}
    return delete_crop(media_id)


def get_video_config(media_id: int) -> dict:
    """Return a video's profile: ``{mode, fps, mod, base, short_side}``.

    Reads the *source* video's row, so asking a clip returns the setting its
    editor opens with. An unset video answers the factory profile rather than
    nothing — there is always a grid to snap to. ``mod`` and ``base`` are the
    frame rule (valid counts are ``mod * n + base``): fixed for Wan and LTX,
    the typed one for custom.
    """
    source_id = source_of(media_id)
    row = _query_one(
        "SELECT fps_mode, target_fps, frame_step, frame_base FROM media "
        "WHERE id = ?",
        (source_id,),
    )
    mode = clips.normalize_mode(row["fps_mode"] if row else None)
    preset = clips.profile(mode)
    fps = clips.normalize_fps(
        row["target_fps"] if row and row["target_fps"] else preset["fps"],
        preset["fps"],
    )
    mod, base = clips.frame_rule(
        mode,
        row["frame_step"] if row else None,
        row["frame_base"] if row else None,
    )
    return {
        "media_id": source_id,
        "mode": mode,
        "fps": fps,
        "mod": mod,
        "base": base,
        "short_side": preset["short_side"],
        "frames": preset["frames"],
    }


def set_video_config(
    media_id: int, mode=None, fps=None, mod=None, base=None
) -> dict:
    """Set a video's training profile; return the stored configuration.

    A preset mode carries its own fps unless one is given explicitly, so
    picking "Wan" is enough to move the whole video onto the 16 fps / ``4n+1``
    grid. Existing clips are left untouched: they keep the fps they were cut
    at until the editor re-snaps them.

    ``mod`` and ``base`` set the custom profile's frame rule (``17n+5``).
    They are kept when another profile is picked in between, and a custom
    video never given one is free (``1n+1``).
    """
    source_id = source_of(media_id)
    current = get_video_config(source_id)
    new_mode = clips.normalize_mode(mode if mode else current["mode"])
    default_fps = clips.profile(new_mode)["fps"] if mode else current["fps"]
    new_fps = clips.normalize_fps(
        fps if fps is not None else default_fps, default_fps
    )
    rule = _stored_rule(source_id)
    if mod is not None or base is not None:
        kept = rule or (1, 1)
        rule = clips.normalize_rule(
            kept[0] if mod is None else mod,
            kept[1] if base is None else base,
        )
    with closing(db.connect()) as conn:
        with conn:
            conn.execute(
                "UPDATE media SET fps_mode = ?, target_fps = ?, "
                "frame_step = ?, frame_base = ?, "
                "updated_at = datetime('now') WHERE id = ?",
                (
                    new_mode,
                    new_fps,
                    rule[0] if rule else None,
                    rule[1] if rule else None,
                    source_id,
                ),
            )
    return get_video_config(source_id)


def _stored_rule(media_id: int):
    """Return a video's saved custom ``(mod, base)`` rule, or None."""
    row = _query_one(
        "SELECT frame_step, frame_base FROM media WHERE id = ?", (media_id,)
    )
    if row is None or row["frame_step"] is None or row["frame_base"] is None:
        return None
    return clips.normalize_rule(row["frame_step"], row["frame_base"])


def set_video_timing(media_id: int, duration_sec=None, source_fps=None):
    """Persist a source video's probed duration and native frame rate.

    Written by the Index chain beside the dimensions and hashes (see
    :func:`src.sqlite_store.media.set_media_index`), from the same cheap
    container probe — :func:`src.clips.probe`. They back the ▶ duration badge
    on every video thumbnail and the grids' duration sorts, which rank in SQL
    because the grids page in the database.

    ``None`` means "unknown" (an unreadable container, an image the caller
    never probed) and is stored as NULL, which always sorts last.
    """
    with closing(db.connect()) as conn:
        with conn:
            conn.execute(
                "UPDATE media SET duration_sec = ?, source_fps = ? "
                "WHERE id = ?",
                (duration_sec, source_fps, media_id),
            )


def dataset_video_sources(dataset_id: int) -> list:
    """Return the source video ids a dataset's video entries resolve to.

    A dataset holds videos both directly and through clips; a clip's profile
    lives on its parent (see :func:`get_video_config`), so both collapse to
    the same source here. Ordered and de-duplicated, so a video framed into
    several segments is configured once.
    """
    type_sql, type_params = _media_type_sql(MEDIA_TYPE_VIDEO)
    rows = _query_all(
        "SELECT DISTINCT COALESCE(m.parent_media_id, m.id) AS source_id "
        "FROM dataset_media dm JOIN media m ON m.id = dm.media_id "
        "WHERE dm.dataset_id = ? AND m.deleted_at IS NULL"
        + type_sql
        + " ORDER BY source_id",
        (dataset_id, *type_params),
    )
    return [row["source_id"] for row in rows]


def dataset_video_config(dataset_id: int) -> dict:
    """Return the profile a dataset's videos share, or how they diverge.

    ``mode`` is the common profile key when every video agrees, else
    ``"mixed"``; ``fps``, ``mod`` and ``base`` (the frame rule) likewise are
    the shared value or ``None``. ``videos`` counts the source videos the
    bulk control would write to — zero means the dataset has none and the
    control is not shown at all.
    """
    sources = dataset_video_sources(dataset_id)
    configs = [get_video_config(source_id) for source_id in sources]
    summary = {"videos": len(sources)}
    for key in ("mode", "fps", "mod", "base"):
        values = {config[key] for config in configs}
        summary[key] = values.pop() if len(values) == 1 else None
    summary["mode"] = summary["mode"] or "mixed"
    return summary


def set_dataset_video_config(
    dataset_id: int, mode=None, fps=None, mod=None, base=None
) -> dict:
    """Apply one training profile to every video of a dataset.

    The bulk counterpart of :func:`set_video_config`, with the same rules per
    video (a preset mode carries its own fps unless one is given, and existing
    clips keep the fps they were cut at until re-edited). Returns the
    resulting :func:`dataset_video_config` summary.
    """
    for source_id in dataset_video_sources(dataset_id):
        set_video_config(source_id, mode, fps, mod, base)
    return dataset_video_config(dataset_id)
