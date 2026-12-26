"""Caption version routes: the "⑂ Versions" overlay of the Caption tab.

A thin adapter over :mod:`src.caption_versions` — the overlay reads one
page of media at a time (the very keys the caption grid shows) and writes
through the same revision model the caption box already uses. Every write
is light SQL, so none of these routes goes through the job queue.
"""

from fastapi import APIRouter, HTTPException, Query

from server.schemas import (
    VersionAliasBody,
    VersionBranchBody,
    VersionBulkBody,
    VersionHeadBody,
    VersionPinBody,
)
from src import caption_versions

router = APIRouter(prefix="/api/versions", tags=["versions"])


@router.get("/overview")
def overview(
    dataset_id: int,
    caption_type: str,
    keys: list[str] = Query(default=[]),
) -> dict:
    """Return the overlay's left-column rows for a page of media."""
    return {"items": caption_versions.overview(dataset_id, keys, caption_type)}


@router.get("/tree")
def tree(dataset_id: int, caption_type: str, key: str) -> dict:
    """Return one media's version tree, newest node first."""
    return caption_versions.tree(dataset_id, key, caption_type)


@router.post("/head")
def set_head(body: VersionHeadBody) -> dict:
    """Move a caption's shared head onto one of its revisions."""
    if not caption_versions.set_head(body.revision_id):
        raise HTTPException(status_code=404, detail="revision not found")
    return {"ok": True}


@router.post("/pin")
def set_pin(
    dataset_id: int, caption_type: str, key: str, body: VersionPinBody
) -> dict:
    """Freeze the dataset on a revision, or release it back to the head."""
    if not caption_versions.set_pin(
        dataset_id, key, caption_type, body.revision_id
    ):
        raise HTTPException(status_code=404, detail="caption not found")
    return {"ok": True}


@router.post("/branch")
def branch(dataset_id: int, body: VersionBranchBody) -> dict:
    """Start a sub-tree at a revision; only this dataset is pinned to it."""
    revision_id = caption_versions.branch(
        dataset_id, body.revision_id, body.label
    )
    if revision_id is None:
        raise HTTPException(status_code=404, detail="revision not found")
    return {"revision_id": revision_id}


@router.post("/alias")
def set_alias(body: VersionAliasBody) -> dict:
    """Name a revision, or clear its name with an empty alias."""
    if not caption_versions.set_alias(body.revision_id, body.alias):
        raise HTTPException(status_code=404, detail="revision not found")
    return {"ok": True}


@router.delete("/revision")
def delete_revision(revision_id: int) -> dict:
    """Delete a revision; its children reattach to its parent.

    409 when the revision is a caption's head or a dataset points at it —
    the overlay disables the button for those, this is the guard behind it.
    """
    if not caption_versions.delete(revision_id):
        raise HTTPException(status_code=409, detail="revision in use")
    return {"ok": True}


@router.post("/bulk")
def bulk(dataset_id: int, caption_type: str, body: VersionBulkBody) -> dict:
    """Apply one version operation to the checked media of the page."""
    try:
        return caption_versions.bulk(
            dataset_id,
            body.keys,
            caption_type,
            body.action,
            body.label,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
