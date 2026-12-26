"""Clip routes: the virtual, non-destructive video aliases of a media.

A clip creates no file (see :mod:`src.clips`): it is a trimmed, cropped
segment of a source video, living as a dataset entry and rendered by ffmpeg
only when the dataset is deployed. These routes are all light and
synchronous — creating a clip writes a row and nothing else.

Two of them exist purely for the editor: ``/frame`` decodes one frame at a
timestamp (the timeline's thumbnail strip) and ``/waveform`` reduces the audio
track to a bar envelope, cached per source file so an hours-long video is
decoded once per session.
"""

import io

from fastapi import APIRouter, HTTPException, Response

from server.schemas import (
    ClipConfigBody,
    ClipCreateBody,
    ClipPlaceBody,
    ClipUpdateBody,
)
from src import clips as clip_engine
from src import sqlite_store as store
from src.media import is_video_file

router = APIRouter(prefix="/api/clips", tags=["clips"])

# Audio envelopes already computed, keyed by ``(path, mtime, buckets)``. A
# waveform is expensive on a long source and never changes for a given file,
# so it is worth keeping for the life of the process.
_WAVEFORMS: dict = {}

# How many envelopes are kept before the oldest is dropped.
_WAVEFORM_CACHE_SIZE = 12


def clip_card(item: dict) -> dict | None:
    """Return a media dict's clip descriptor, or None on any other media.

    The dataset grid badges a video alias with its duration and frame count,
    and reopens the editor on the right segment, so a card needs the range,
    the rectangle and the target fps — never the parent's whole timing.
    """
    span = item.get("clip_range")
    if not span or not item.get("parent_media_id"):
        return None
    fps = clip_engine.normalize_fps(item.get("clip_fps"))
    return {
        "parent_media_id": item["parent_media_id"],
        "range": span,
        "rect": item.get("crop_rect"),
        "ratio": item.get("crop_ratio") or "free",
        "fps": fps,
        "mute": bool(item.get("clip_mute")),
        "frames": clip_engine.frames_between(span["start"], span["end"], fps),
        "duration": round(span["end"] - span["start"], 3),
        "width": item.get("width"),
        "height": item.get("height"),
    }


def _clip_payload(clip: dict) -> dict:
    """Return one clip as the front-end shape (segment, crop, deploy size).

    The deploy size is resolved off the clip's own target fps, exactly as the
    renderer does (see :func:`src.sqlite_store.clips.clip_spec`), so what a
    panel promises is what ends up in the deploy folder.
    """
    preset = clip_engine.profile(clip_engine.mode_of_fps(clip["fps"]))
    deploy = clip_engine.deploy_size(
        clip["width"] or 1, clip["height"] or 1, preset["short_side"]
    )
    return {
        **{
            key: clip[key]
            for key in (
                "id",
                "parent_media_id",
                "range",
                "rect",
                "ratio",
                "fps",
                "mute",
                "frames",
                "duration",
                "width",
                "height",
            )
        },
        "deploy_width": deploy[0],
        "deploy_height": deploy[1],
        "thumb": f"/api/media/{clip['id']}/thumb",
        "dataset_ids": clip.get("dataset_ids", []),
    }


def _video_source(media_id: int) -> dict:
    """Return a resolved, readable source video, or raise the right error."""
    found = store.get_media_display(media_id)
    if found is None:
        raise HTTPException(status_code=404, detail="media not found")
    media = dict(found)
    if media["parent_media_id"]:
        raise HTTPException(
            status_code=400, detail="an alias cannot be aliased"
        )
    if media["missing"]:
        raise HTTPException(status_code=404, detail="file missing on disk")
    if not is_video_file(f"x.{media['file_extension']}"):
        raise HTTPException(
            status_code=400, detail="only a video has a video alias"
        )
    return media


@router.get("/source/{media_id}")
def clip_source(media_id: int) -> dict:
    """Return what the video-alias editor needs to open on a video.

    The source's timing (duration, fps, dimensions, audio track) is probed
    live — the index stores none of it — alongside the video's training
    profile and the clean fps decimations the editor offers as chips.
    ``ffmpeg`` tells the front whether the feature can be used at all: without
    it a segment could be framed but never deployed.
    """
    media = _video_source(store.source_of(media_id))
    info = clip_engine.probe(media["eff_path"])
    config = store.get_video_config(media["id"])
    return {
        "media_id": media["id"],
        "name": media["name"],
        "width": info["width"] or media["width"] or 0,
        "height": info["height"] or media["height"] or 0,
        "duration": info["duration"],
        "fps": info["fps"],
        "has_audio": info["has_audio"],
        "file": f"/api/media/{media['id']}/file",
        "config": config,
        "profiles": clip_engine.PROFILES,
        "decimations": [
            {"fps": fps, "divisor": divisor}
            for fps, divisor in clip_engine.decimations(info["fps"])
        ],
        "resample": clip_engine.resample_kind(info["fps"], config["fps"]),
        "ffmpeg": clip_engine.has_ffmpeg(),
    }


@router.get("/frame/{media_id}")
def clip_frame(media_id: int, t: float = 0.0, width: int = 240) -> Response:
    """Return one frame of a video as JPEG, for the timeline's thumbnails.

    Decoded with OpenCV by timestamp, so a cell of an hours-long source costs
    the same as one of a short clip and no process is spawned per thumbnail.
    """
    media = _video_source(store.source_of(media_id))
    frame = clip_engine.frame_at(media["eff_path"], t)
    if frame is None:
        raise HTTPException(status_code=404, detail="frame unreadable")
    width = max(32, min(1024, int(width)))
    if frame.width > width:
        height = max(1, round(frame.height * width / frame.width))
        frame = frame.resize((width, height))
    buffer = io.BytesIO()
    frame.save(buffer, format="JPEG", quality=80)
    return Response(
        content=buffer.getvalue(),
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@router.get("/waveform/{media_id}")
def clip_waveform(media_id: int, buckets: int = 0) -> dict:
    """Return a video's audio envelope as bars in ``[0, 1]``.

    An empty list means no audio track, no ffmpeg or an unreadable stream —
    the timeline then simply draws no waveform, which is not an error.
    """
    media = _video_source(store.source_of(media_id))
    size = buckets or clip_engine.WAVEFORM_BUCKETS
    return {"bars": _cached_waveform(media["eff_path"], size)}


def _cached_waveform(path: str, buckets: int) -> list:
    """Return a cached audio envelope, computing it on the first ask."""
    # pylint: disable=import-outside-toplevel  # Only needed for the key.
    import os

    try:
        key = (path, os.path.getmtime(path), buckets)
    except OSError:
        return []
    if key not in _WAVEFORMS:
        if len(_WAVEFORMS) >= _WAVEFORM_CACHE_SIZE:
            _WAVEFORMS.pop(next(iter(_WAVEFORMS)))
        _WAVEFORMS[key] = clip_engine.waveform(path, buckets)
    return _WAVEFORMS[key]


@router.get("")
def list_clips(media_id: int, dataset_id: int | None = None) -> dict:
    """Return the video aliases of a media's *source*, marked on a dataset.

    Pass an ordinary video and these are its own clips; pass a clip and these
    are its siblings — the panels offer the same list either way, since a clip
    is always re-cut from the video it aliases. ``in_dataset`` marks the clips
    already standing in ``dataset_id``.
    """
    payloads = []
    for row in store.list_clips(store.source_of(media_id)):
        payload = _clip_payload(row)
        payload["in_dataset"] = dataset_id in row["dataset_ids"]
        payloads.append(payload)
    return {"clips": payloads}


@router.get("/config/dataset/{dataset_id}")
def dataset_config(dataset_id: int) -> dict:
    """Return the profile a dataset's videos share (or ``mixed``).

    Backs the Caption grid's "Target fps — all videos" bar; ``videos`` is 0
    for a dataset with none, which is when the bar is not shown at all.
    """
    return store.dataset_video_config(dataset_id)


@router.post("/config/dataset/{dataset_id}")
def set_dataset_config(dataset_id: int, body: ClipConfigBody) -> dict:
    """Set one training profile on every video of a dataset at once.

    The bulk form of :func:`set_config`, for datasets whose videos all train
    the same model. Existing clips keep the fps they were cut at until they
    are re-edited, exactly as for a single video.
    """
    return store.set_dataset_video_config(
        dataset_id, body.mode, body.fps, body.mod, body.base
    )


@router.post("/config/{media_id}")
def set_config(media_id: int, body: ClipConfigBody) -> dict:
    """Set a video's training profile (Wan / LTX / custom and target fps).

    Custom also takes the frame rule ``mod * n + base``. Stored on the
    source video, so every segment cut out of it opens on the same frame
    grid. Existing clips keep the fps they were cut at until they
    are re-edited.
    """
    _video_source(store.source_of(media_id))
    return store.set_video_config(
        media_id, body.mode, body.fps, body.mod, body.base
    )


@router.post("")
def create_clip(body: ClipCreateBody) -> dict:
    """Create a video alias and place it in a dataset.

    An identical segment of the same video resolves to the clip that already
    exists rather than a duplicate, so the route is safe to replay.
    """
    try:
        clip_id = store.create_clip(
            body.media_id,
            body.range.model_dump(),
            body.rect.model_dump() if body.rect else None,
            body.fps,
            body.mute,
            body.ratio,
        )
        placed = store.place_clip(body.dataset_id, clip_id, body.mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    clip = store.get_clip(clip_id)
    clip["dataset_ids"] = [body.dataset_id]
    return {**_clip_payload(clip), **placed}


@router.post("/{clip_id}")
def update_clip(clip_id: int, body: ClipUpdateBody) -> dict:
    """Re-edit a clip; its quality, grounding and scores are invalidated."""
    try:
        clip = store.update_clip(
            clip_id,
            body.range.model_dump() if body.range else None,
            body.rect.model_dump() if body.rect else None,
            body.fps,
            body.mute,
            body.ratio,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _clip_payload(clip)


@router.post("/{clip_id}/place")
def place_clip(clip_id: int, body: ClipPlaceBody) -> dict:
    """Add an existing clip to a dataset (replacing its video, or beside)."""
    try:
        return store.place_clip(body.dataset_id, clip_id, body.mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/{clip_id}")
def delete_clip(clip_id: int) -> dict:
    """Delete a clip; its source video takes its place in the datasets."""
    result = store.delete_clip(clip_id)
    if not result["deleted"]:
        raise HTTPException(status_code=404, detail="video alias not found")
    return result
