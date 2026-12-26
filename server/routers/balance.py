"""Balance routes: the family distribution of a dataset, and its solver.

Four thin adapters over :mod:`src.balance`: the dataset's family tree
(read/write), the solver settings, the live distribution the sunburst and
legend render, and one paged screen of the media behind a selected family.
Everything here is a plain synchronous read — no model, no GPU, so no job.

Reading the distribution also *writes*: the solver's repeat counts are
persisted on the dataset so a deploy can materialise them without recomputing
anything. The grid reads the same distribution without persisting, so one
render of the tab never writes twice.
"""

from fastapi import APIRouter

from server import thumbs
from server.routers import clips, crops
from server.schemas import BalanceGroupsBody, BalanceSettingsBody
from src import balance
from src import quality
from src import sqlite_store as store
from src import storage

router = APIRouter(prefix="/api/balance", tags=["balance"])

#: How many family labels a tile shows before it stops (the deepest win).
MAX_TILE_CHIPS = 3


@router.get("/groups")
def get_groups(dataset_id: int) -> dict:
    """Return the family tree saved with a dataset."""
    return {
        "tree": balance.normalize_tree(
            store.get_tag_balance_groups(dataset_id)
        )
    }


@router.put("/groups")
def put_groups(body: BalanceGroupsBody) -> dict:
    """Replace a dataset's family tree with the one the panel holds."""
    tree = balance.normalize_tree(body.tree)
    store.set_tag_balance_groups(body.dataset_id, tree)
    return {"tree": tree}


@router.put("/settings")
def put_settings(body: BalanceSettingsBody) -> dict:
    """Replace a dataset's solver settings; return them as stored."""
    store.set_balance_settings(
        body.dataset_id, body.tolerance, body.max_repeats
    )
    return store.get_balance_settings(body.dataset_id)


@router.get("/distribution")
def get_distribution(dataset_id: int, include_hidden: bool = False) -> dict:
    """Return the dataset's spread across its families (no media ids)."""
    data = balance.distribution(dataset_id, include_hidden=include_hidden)
    data.pop("no_match_media_ids", None)
    data.pop("repeats", None)
    data["nodes"] = [
        {
            key: value
            for key, value in node.items()
            if key not in ("media_ids", "pool_ids")
        }
        for node in data["nodes"]
    ]
    return data


@router.get("/grid")
def get_grid(
    dataset_id: int,
    node: str = "",
    include_hidden: bool = False,
    offset: int = 0,
    limit: int = 40,
    quality_metric: str | None = None,
) -> dict:
    """Return one paged screen of the media of a family (or of them all).

    The family is resolved server-side from the same distribution the
    sunburst shows, so the client never has to ship a media-id list back.
    """
    data = balance.distribution(
        dataset_id, include_hidden=include_hidden, persist=False
    )
    rows = {row["id"]: row for row in data["nodes"]}
    media_filter, stale = _selection(node, rows, data)
    if stale:
        # The selection named a family the edits just removed.
        return {"total": 0, "items": [], "stale": True}
    total = storage.count_media(dataset_id, media_id_filter=media_filter)
    page = storage.list_media_page(
        dataset_id,
        offset,
        limit,
        quality_metric_selected=quality_metric,
        media_id_filter=media_filter,
    )
    chips = _chips_by_media(data["nodes"])
    repeats = data["repeats"]
    return {
        "total": total,
        "items": thumbs.stamp([_card(item, chips, repeats) for item in page]),
        "stale": False,
    }


def _selection(node: str, rows: dict, data: dict):
    """Return ``(media_id_filter, stale)`` for the selected family.

    Two shapes of key: a node id, and ``none`` — what no root family
    matched.
    """
    if not node:
        every = [
            media_id for row in rows.values() for media_id in row["media_ids"]
        ]
        return every + data["no_match_media_ids"], False
    if node == balance.NO_MATCH_KEY:
        return data["no_match_media_ids"], False
    row = rows.get(node)
    if row is None:
        return [], True
    return row["media_ids"], False


def _chips_by_media(nodes) -> dict:
    """Return ``{media_id: [{node_id, label}]}`` — a tile's family chips.

    Deepest families first: a media of ``woman / portrait / smiling`` is
    better described by ``smiling`` than by ``woman`` when the tile only has
    room for a few chips.
    """
    chips: dict = {}
    for node in sorted(nodes, key=lambda row: -row["depth"]):
        for media_id in node["media_ids"]:
            entries = chips.setdefault(media_id, [])
            if len(entries) < MAX_TILE_CHIPS:
                entries.append({"node_id": node["id"], "label": node["label"]})
    return chips


def _card(item, chips, repeats) -> dict:
    """Assemble one Balance tile from a media dict and its family chips."""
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
        "repeats": repeats.get(int(key), 1),
        "crop": crops.crop_card(item),
        "clip": clips.clip_card(item),
    }
