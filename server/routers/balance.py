"""Balance routes: the word-group distribution of a dataset's captions.

Three thin adapters over :mod:`src.caption_balance`: the dataset's word
groups (read/write), the live distribution the donut and legend render, and
one paged screen of the media behind a selected bucket. Everything here is a
plain synchronous read — no model, no GPU, so no job.
"""

from fastapi import APIRouter

from server.routers import clips, crops
from server.schemas import BalanceGroupsBody
from src import caption_balance
from src import quality
from src import sqlite_store as store
from src import storage

router = APIRouter(prefix="/api/balance", tags=["balance"])


@router.get("/groups")
def get_groups(dataset_id: int) -> dict:
    """Return the word groups saved with a dataset."""
    return {
        "groups": caption_balance.normalize_groups(
            store.get_balance_groups(dataset_id)
        )
    }


@router.put("/groups")
def put_groups(body: BalanceGroupsBody) -> dict:
    """Replace a dataset's word groups with the ones the panel holds."""
    groups = caption_balance.normalize_groups(body.groups)
    store.set_balance_groups(body.dataset_id, groups)
    return {"groups": groups}


@router.get("/distribution")
def get_distribution(
    dataset_id: int, caption_type: str, include_hidden: bool = False
) -> dict:
    """Return the dataset's spread across its groups (no media ids)."""
    data = caption_balance.distribution(
        dataset_id, caption_type, include_hidden=include_hidden
    )
    data["buckets"] = [
        {key: value for key, value in bucket.items() if key != "media_ids"}
        for bucket in data["buckets"]
    ]
    return data


@router.get("/grid")
def get_grid(
    dataset_id: int,
    caption_type: str,
    bucket: str = "",
    include_hidden: bool = False,
    offset: int = 0,
    limit: int = 40,
    quality_metric: str | None = None,
) -> dict:
    """Return one paged screen of the media of a bucket (or of them all).

    The bucket is resolved server-side from the same distribution the donut
    shows, so the client never has to ship a media-id list back.
    """
    data = caption_balance.distribution(
        dataset_id, caption_type, include_hidden=include_hidden
    )
    buckets = {item["key"]: item for item in data["buckets"]}
    selected = buckets.get(bucket) if bucket else None
    if bucket and selected is None:
        # The selection named a combination the edits just dissolved.
        return {"total": 0, "items": [], "stale": True}
    media_filter = (
        selected["media_ids"]
        if selected is not None
        else _all_media_ids(data["buckets"])
    )
    total = storage.count_media(dataset_id, media_id_filter=media_filter)
    page = storage.list_media_page(
        dataset_id,
        offset,
        limit,
        quality_metric_selected=quality_metric,
        media_id_filter=media_filter,
    )
    chips = _chips_by_media(data["buckets"], data["groups"])
    return {
        "total": total,
        "items": [_card(item, chips) for item in page],
        "stale": False,
    }


def _all_media_ids(buckets) -> list:
    """Return every media id the distribution counted."""
    return [media_id for bucket in buckets for media_id in bucket["media_ids"]]


def _chips_by_media(buckets, groups) -> dict:
    """Return ``{media_id: [{group_id, label}]}`` — a tile's group chips."""
    labels = {group["id"]: group["label"] for group in groups}
    chips: dict = {}
    for bucket in buckets:
        entries = [
            {"group_id": group_id, "label": labels.get(group_id) or "untitled"}
            for group_id in bucket["group_ids"]
        ]
        for media_id in bucket["media_ids"]:
            chips[media_id] = entries
    return chips


def _card(item, chips) -> dict:
    """Assemble one Balance tile from a media dict and its group chips."""
    key = item["key"]
    return {
        "key": key,
        "name": item["name"],
        "is_video": item["is_video"],
        "duration": item["duration_sec"],
        "missing": item["missing"],
        "hidden": item["hidden"],
        "thumb": f"/api/media/{key}/thumb",
        "quality": quality.normalize_score(
            item["quality_metric"], item["quality_score"]
        ),
        "groups": chips.get(int(key), []),
        "crop": crops.crop_card(item),
        "clip": clips.clip_card(item),
    }
