"""Media file serving: cached thumbnails and full-resolution originals.

Replaces Gradio's ``set_static_paths`` indirection. Thumbnails back every
grid; originals back the detail-panel preview and the zoom lightbox.
Starlette's :class:`~starlette.responses.FileResponse` handles HTTP Range
requests, so video scrubbing and large-image zoom stream correctly.
"""

import os

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import FileResponse

from server.thumbs import version_of
from src import clips, index_steps, settings, thumbnails, watermark
from src.media import is_video_file
from src.sqlite_store import clips as clips_store
from src.sqlite_store import media as media_store

router = APIRouter(prefix="/api/media", tags=["media"])

# For a URL naming the exact pixels it serves (see server.thumbs).
_CACHE_FOREVER = {"Cache-Control": "private, max-age=31536000, immutable"}


def _thumbnail_response(request: Request, path, is_current: bool) -> Response:
    """Return a thumbnail, or an empty 304 when the browser holds it.

    ``is_current`` marks a request whose version matches the served pixels:
    only that answer may be cached for good. Any other keeps the browser's
    default policy.
    """
    response = FileResponse(
        str(path),
        stat_result=os.stat(path),
        headers=_CACHE_FOREVER if is_current else None,
    )
    if request.headers.get("if-none-match") != response.headers["etag"]:
        return response
    kept = ("etag", "last-modified", "cache-control")
    return Response(
        status_code=304,
        headers={
            name: response.headers[name]
            for name in kept
            if name in response.headers
        },
    )


@router.get("/{media_id}/thumb")
def get_thumbnail(media_id: int, request: Request, v: str = "") -> Response:
    """Return the media's cached 512px thumbnail, generating it if needed.

    A watermark-patched media is thumbnailed from its *composited* image
    (patches over the original) and cached under the composite's own key, so
    the erased watermark shows in the grid without ever touching the source.
    When the "thumbs" index step is off, an unpatched image is served straight
    from disk; a composited one still gets a thumbnail so the patch is
    visible. A video always gets its cached first frame.

    ``v`` is the version the grids put in the URL (see
    :mod:`server.thumbs`); a stale one is served, but not cached for good.
    """
    row = media_store.get_media(media_id)
    if row is None:
        raise HTTPException(status_code=404, detail="media not found")
    source, composed_sha = watermark.display_source(media_id)
    if source is None:
        raise HTTPException(status_code=404, detail="file missing on disk")
    is_current = v == version_of(row["sha256"], composed_sha)
    clipped = _clip_thumbnail(media_id, source, row["sha256"])
    if clipped is not None:
        return _thumbnail_response(request, clipped, is_current)
    thumbs_off = not settings.is_index_step_enabled(index_steps.THUMBS)
    if thumbs_off and composed_sha is None and not is_video_file(source):
        # The user's own file, which may be edited in place at any time.
        return _thumbnail_response(request, source, False)
    path = thumbnails.ensure_thumbnail(source, composed_sha or row["sha256"])
    if path is None:
        raise HTTPException(status_code=404, detail="no thumbnail")
    return _thumbnail_response(request, path, is_current)


def _clip_thumbnail(media_id: int, source: str, sha256: str):
    """Return a video alias's cached thumbnail, or None on any other media.

    A clip's effective file *is* its source video (it is strictly virtual, see
    :mod:`src.clips`), so the generic path would cache the whole take's first
    frame under the alias's own key. Its thumbnail is instead the first frame
    of its segment, cropped to its rectangle — what the card should show, and
    what the alias actually contains.
    """
    spec = clips_store.clip_spec(media_id)
    if spec is None:
        return None
    cached = thumbnails.thumbnail_path(sha256)
    if cached.exists():
        return cached
    return thumbnails.ensure_from_image(
        clips.segment_frame(source, spec), sha256
    )


@router.get("/{media_id}/file")
def get_original(media_id: int) -> FileResponse:
    """Return the media's display file (Range-enabled, for zoom/video).

    Composited (patches applied) when the media carries watermark patches,
    else the plain original — the source file is never modified.
    """
    source, _composed_sha = watermark.display_source(media_id)
    if source is None:
        raise HTTPException(status_code=404, detail="file missing on disk")
    return FileResponse(str(source))


@router.get("/{media_id}/original")
def get_raw_original(media_id: int) -> FileResponse:
    """Return the media's untouched source file (never composited).

    The Watermark Lab's before/after comparators need the raw original — the
    watermark still visible — alongside the composited ``/file`` view.
    """
    source = media_store.effective_file(media_id)
    if source is None:
        raise HTTPException(status_code=404, detail="file missing on disk")
    return FileResponse(str(source))
