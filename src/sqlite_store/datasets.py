"""Dataset repository: CRUD, media links and trigger words.

The ``dataset_media`` link carries the per-dataset ``hidden``
flag and ``repeats`` (the deploy copy count); trigger words are
per-dataset and prefixed to every deployed caption.
"""

import sqlite3
from contextlib import closing

from src import db
from src.sqlite_store.base import (
    SORT_CAPTION_SCORE_ASC,
    SORT_CAPTION_SCORE_DESC,
    SORT_DURATION_ASC,
    SORT_DURATION_DESC,
    _media_type_sql,
    _query_all,
    _query_one,
    _sort_order_by,
    _write,
)
from src.sqlite_store.media import _VIDEO_EXTS, _media_dicts


def create_dataset(name: str, description: str = "") -> int:
    """Create a dataset and return its id.

    Parameters
    ----------
    name : str
        The dataset name (unique).
    description : str, optional
        A free-text description.

    Returns
    -------
    int
        The new dataset's id.

    Raises
    ------
    ValueError
        If a dataset with this name already exists, or the name is empty.
    """
    name = (name or "").strip()
    if not name:
        raise ValueError("Dataset name must not be empty.")
    try:
        return _write(
            "INSERT INTO dataset (name, description) VALUES (?, ?)",
            (name, description),
        )
    except sqlite3.IntegrityError as exc:
        raise ValueError(f"A dataset named {name!r} already exists.") from exc


def list_datasets() -> list:
    """Return all datasets ordered by name."""
    return _query_all("SELECT * FROM dataset ORDER BY name")


def get_dataset(dataset_id: int):
    """Return a dataset row by id, or None."""
    return _query_one("SELECT * FROM dataset WHERE id = ?", (dataset_id,))


def get_dataset_by_name(name: str):
    """Return a dataset row by name, or None."""
    return _query_one("SELECT * FROM dataset WHERE name = ?", (name,))


def update_dataset(
    dataset_id: int,
    name: str = None,
    description: str = None,
    deploy_name: str = None,
    deploy_resolution: int = None,
    deploy_split_audio: bool = None,
) -> None:
    """Update a dataset's fields (and its ``updated_at``).

    ``deploy_name`` is the deploy target path (relative to the deploy root,
    its last segment naming the folder); an empty (whitespace-only) value is
    stored as NULL, meaning "use the dataset name".
    ``deploy_resolution`` is the deploy resize target in pixels (the shortest
    image side); ``0`` disables resizing (media deployed verbatim).
    ``deploy_split_audio`` routes silent videos to a ``_NOAUDIO`` sibling
    folder at deploy time (see :func:`src.deploy.deploy_dataset`).
    """
    fields, params = [], []
    if name is not None:
        fields.append("name = ?")
        params.append(name.strip())
    if description is not None:
        fields.append("description = ?")
        params.append(description)
    if deploy_name is not None:
        fields.append("deploy_name = ?")
        params.append(deploy_name.strip() or None)
    if deploy_resolution is not None:
        fields.append("deploy_resolution = ?")
        params.append(max(0, int(deploy_resolution)))
    if deploy_split_audio is not None:
        fields.append("deploy_split_audio = ?")
        params.append(int(bool(deploy_split_audio)))
    if not fields:
        return
    fields.append("updated_at = datetime('now')")
    params.append(dataset_id)
    with closing(db.connect()) as conn:
        with conn:
            conn.execute(
                f"UPDATE dataset SET {', '.join(fields)} WHERE id = ?", params
            )


def delete_dataset(dataset_id: int) -> None:
    """Delete a dataset and its links (cascades to dataset_* rows)."""
    with closing(db.connect()) as conn:
        with conn:
            conn.execute("DELETE FROM dataset WHERE id = ?", (dataset_id,))


def add_media_to_dataset(
    dataset_id: int, media_id: int, hidden: bool = False
) -> int:
    """Link a media to a dataset (idempotent); return the link row id."""
    with closing(db.connect()) as conn:
        with conn:
            conn.execute(
                "INSERT OR IGNORE INTO dataset_media "
                "(dataset_id, media_id, hidden) VALUES (?, ?, ?)",
                (dataset_id, media_id, int(hidden)),
            )
            row = conn.execute(
                "SELECT id FROM dataset_media "
                "WHERE dataset_id = ? AND media_id = ?",
                (dataset_id, media_id),
            ).fetchone()
    return row["id"]


def remove_media_from_dataset(dataset_id: int, media_id: int) -> None:
    """Unlink a media from a dataset (its captions are left intact)."""
    with closing(db.connect()) as conn:
        with conn:
            conn.execute(
                "DELETE FROM dataset_media "
                "WHERE dataset_id = ? AND media_id = ?",
                (dataset_id, media_id),
            )


def add_media_ids_to_dataset(dataset_id: int, media_ids) -> int:
    """Link many media to a dataset in one transaction.

    Idempotent per media (``INSERT OR IGNORE``): already-linked media are
    left untouched. One transaction for the whole batch, so a bulk "Add all"
    over a large filtered library is a single write instead of one
    connection per media.

    Returns
    -------
    int
        How many media were actually (newly) linked.
    """
    with closing(db.connect()) as conn:
        with conn:
            before = conn.total_changes
            conn.executemany(
                "INSERT OR IGNORE INTO dataset_media (dataset_id, media_id) "
                "VALUES (?, ?)",
                [(dataset_id, int(media_id)) for media_id in media_ids],
            )
            return conn.total_changes - before


def remove_media_ids_from_dataset(dataset_id: int, media_ids) -> int:
    """Unlink many media from a dataset in one transaction.

    The mirror of :func:`add_media_ids_to_dataset` (captions are left
    intact, unknown ids are ignored).

    Returns
    -------
    int
        How many media were actually unlinked.
    """
    with closing(db.connect()) as conn:
        with conn:
            before = conn.total_changes
            conn.executemany(
                "DELETE FROM dataset_media "
                "WHERE dataset_id = ? AND media_id = ?",
                [(dataset_id, int(media_id)) for media_id in media_ids],
            )
            return conn.total_changes - before


def set_media_hidden(dataset_id: int, media_id: int, hidden: bool) -> None:
    """Set a media's ``hidden`` flag within a dataset (export exclusion)."""
    with closing(db.connect()) as conn:
        with conn:
            conn.execute(
                "UPDATE dataset_media SET hidden = ? "
                "WHERE dataset_id = ? AND media_id = ?",
                (int(hidden), dataset_id, media_id),
            )


def is_media_hidden(dataset_id: int, media_id: int) -> bool:
    """Return a media's ``hidden`` flag in a dataset (False if absent)."""
    row = _query_one(
        "SELECT hidden FROM dataset_media "
        "WHERE dataset_id = ? AND media_id = ?",
        (dataset_id, media_id),
    )
    return bool(row["hidden"]) if row is not None else False


def set_media_repeats_bulk(dataset_id: int, repeats) -> None:
    """Write the deploy repeat count of many media at once.

    The counts come from the Balance solver, which owns them: a media it
    dropped out of the train set gets ``0``, and a deploy skips it. One
    transaction for the whole dataset, since the solver rewrites every
    media on each recount.

    Parameters
    ----------
    dataset_id : int
        The dataset whose members are rewritten.
    repeats : dict
        ``{media_id: count}``; counts are floored at zero.
    """
    rows = [
        (max(0, int(count)), dataset_id, media_id)
        for media_id, count in repeats.items()
    ]
    if not rows:
        return
    with closing(db.connect()) as conn:
        with conn:
            conn.executemany(
                "UPDATE dataset_media SET repeats = ? "
                "WHERE dataset_id = ? AND media_id = ?",
                rows,
            )


def get_media_repeats(dataset_id: int, media_id: int) -> int:
    """Return a media's deploy repeat count in a dataset (1 if absent)."""
    row = _query_one(
        "SELECT repeats FROM dataset_media "
        "WHERE dataset_id = ? AND media_id = ?",
        (dataset_id, media_id),
    )
    return max(0, row["repeats"]) if row is not None else 1


def get_balance_settings(dataset_id: int) -> dict:
    """Return a dataset's Balance solver settings.

    Returns
    -------
    dict
        ``{"tolerance", "max_repeats"}`` — how many points of exposure a
        family may sit from its target before the tab flags it, and the
        ceiling on a media's repeat count. Defaults are returned for a
        dataset that does not exist.
    """
    row = _query_one(
        "SELECT balance_tolerance, balance_max_repeats FROM dataset "
        "WHERE id = ?",
        (int(dataset_id),),
    )
    if row is None:
        return {"tolerance": 1.0, "max_repeats": 20}
    return {
        "tolerance": float(row["balance_tolerance"]),
        "max_repeats": max(1, int(row["balance_max_repeats"])),
    }


def set_balance_settings(
    dataset_id: int, tolerance: float, max_repeats: int
) -> None:
    """Replace a dataset's Balance solver settings (both at once)."""
    with closing(db.connect()) as conn:
        with conn:
            conn.execute(
                "UPDATE dataset SET balance_tolerance = ?, "
                "balance_max_repeats = ?, updated_at = datetime('now') "
                "WHERE id = ?",
                (
                    # Zero is a real answer: it asks for the target exactly,
                    # and the tab then flags every family that misses it.
                    max(0.0, min(50.0, float(tolerance))),
                    max(1, min(100, int(max_repeats))),
                    int(dataset_id),
                ),
            )


_DATASET_MEDIA_HEAD = (
    "SELECT m.id AS id, m.sha256 AS sha256, "
    "m.file_extension AS file_extension, m.width AS width, "
    "m.height AS height, m.parent_media_id AS parent_media_id, "
    "m.crop_rect AS crop_rect, m.crop_ratio AS crop_ratio, "
    # A video alias needs its segment here too: the card badges it with the
    # duration and frame count, and the display name says "clip", not "crop".
    "m.clip_range AS clip_range, m.clip_fps AS clip_fps, "
    "m.clip_mute AS clip_mute, "
    # Source video timing: the duration badge and the duration sort.
    "m.duration_sec AS duration_sec, m.source_fps AS source_fps, "
    "dm.hidden AS dm_hidden, dm.repeats AS dm_repeats "
    "FROM dataset_media dm JOIN media m ON m.id = dm.media_id"
)
_DATASET_MEDIA_TAIL = " WHERE dm.dataset_id = ? AND m.deleted_at IS NULL"
_DATASET_MEDIA_WHERE = _DATASET_MEDIA_HEAD + _DATASET_MEDIA_TAIL
# A crop (see src.crops) owns no media_file row, so it sorts under its
# *parent's* file name and lands right after the image it frames instead of
# ahead of the whole grid.
_DATASET_MEDIA_ORDER = (
    " ORDER BY (SELECT MIN(mf.path) FROM media_file mf "
    "WHERE mf.media_id = COALESCE(m.parent_media_id, m.id)), "
    "m.parent_media_id IS NOT NULL, m.id"
)
_DATASET_MEDIA_SELECT = _DATASET_MEDIA_WHERE + _DATASET_MEDIA_ORDER

# What a dataset *entry* lasts, which is not always what its media lasts: a
# video alias (see src.clips) is a segment of its source, so it ranks on the
# segment's own length, while a full video ranks on the probed container
# duration. NULL (an image, an image crop, an unindexed video) ranks last.
_ENTRY_DURATION_SQL = (
    "COALESCE("
    "json_extract(m.clip_range, '$.end') "
    "- json_extract(m.clip_range, '$.start'), "
    "m.duration_sec)"
)
_ENTRY_DURATION_ORDER = {
    SORT_DURATION_DESC: (
        f" ORDER BY ({_ENTRY_DURATION_SQL} IS NULL), "
        f"{_ENTRY_DURATION_SQL} DESC, m.id DESC"
    ),
    SORT_DURATION_ASC: (
        f" ORDER BY ({_ENTRY_DURATION_SQL} IS NULL), "
        f"{_ENTRY_DURATION_SQL} ASC, m.id DESC"
    ),
}


# Ranking key of the caption-score sorts: a media's mean reference-free score
# (see src.caption_score) over the revision this *dataset* effectively shows
# for the caption type — the pinned one, else the caption's head, the same
# resolution as :func:`src.sqlite_store.captions.effective_revision_id`. The
# aggregate is a joined sub-select rather than a correlated subquery so its
# two binds sit with the other join parameters, ahead of the WHERE clause.
_CAPTION_SCORE_JOIN = (
    " LEFT JOIN ("
    "SELECT c.media_id AS media_id, AVG(cs.score) AS score "
    "FROM caption c "
    "JOIN caption_type ct ON ct.id = c.caption_type_id AND ct.name = ? "
    "LEFT JOIN dataset_caption dc "
    "ON dc.caption_id = c.id AND dc.dataset_id = ? "
    "JOIN caption_score cs ON cs.revision_id = COALESCE("
    "CASE WHEN dc.mode = 'pinned' THEN dc.revision_id END, "
    "c.head_revision_id) "
    "GROUP BY c.media_id"
    ") cscore ON cscore.media_id = m.id"
)
# A media whose caption was never scored ranks last in both directions, like
# the quality and duration sorts.
_CAPTION_SCORE_ORDER = {
    SORT_CAPTION_SCORE_DESC: (
        " ORDER BY (cscore.score IS NULL), cscore.score DESC, m.id DESC"
    ),
    SORT_CAPTION_SCORE_ASC: (
        " ORDER BY (cscore.score IS NULL), cscore.score ASC, m.id DESC"
    ),
}


def _dataset_media_order(
    sort, quality_metric_selected=None, dataset_id=None, caption_type=None
):
    """Return ``(join_sql, order_sql, params)`` for a dataset grid sort.

    ``sort`` is ``None`` (or an unknown key) for the grid's own default —
    file-name order, each alias right after the media it frames (see
    :data:`_DATASET_MEDIA_ORDER`). The duration sorts rank on the *entry*
    duration (:data:`_ENTRY_DURATION_SQL`); the caption-score sorts join
    :data:`_CAPTION_SCORE_JOIN`, which needs the dataset and the caption type
    to resolve the scored revision (without them the sort has no meaning and
    falls back to the default order); every other ``SORT_*`` constant reuses
    the shared clauses of :func:`src.sqlite_store.base._sort_order_by`, whose
    quality variant carries a join and one bind parameter.
    """
    if sort is None:
        return "", _DATASET_MEDIA_ORDER, []
    if sort in _ENTRY_DURATION_ORDER:
        return "", _ENTRY_DURATION_ORDER[sort], []
    if sort in _CAPTION_SCORE_ORDER:
        if dataset_id is None or not caption_type:
            return "", _DATASET_MEDIA_ORDER, []
        return (
            _CAPTION_SCORE_JOIN,
            _CAPTION_SCORE_ORDER[sort],
            [caption_type, dataset_id],
        )
    join, order, params = _sort_order_by(sort, quality_metric_selected)
    return join, f" ORDER BY {order}", params


def _media_id_filter_sql(media_id_filter):
    """Return an ``AND media_id IN (...)`` fragment and its bind params.

    ``media_id_filter`` restricts a dataset listing to a subset of media
    (the Caption tab's review filter passes the flagged ids). ``None`` (or an
    empty collection) yields an empty fragment; callers short-circuit an
    empty filter to "match nothing" before reaching SQL.
    """
    if not media_id_filter:
        return "", []
    ids = [int(mid) for mid in media_id_filter]
    marks = ",".join("?" * len(ids))
    return f" AND dm.media_id IN ({marks})", ids


def _dataset_media_dicts(rows, quality_metric_selected=None) -> list:
    """Convert dataset-media rows to dicts, files batched, flags carried."""
    dicts = _media_dicts(
        rows,
        hidden_by_id={row["id"]: row["dm_hidden"] for row in rows},
        quality_metric_selected=quality_metric_selected,
    )
    for item, row in zip(dicts, rows):
        item["repeats"] = row["dm_repeats"]
    return dicts


def media_in_dataset(dataset_id: int, quality_metric_selected=None) -> list:
    """Return the media in a dataset as dicts (with their ``hidden`` flag).

    Materializes the whole dataset (a disk stat per media, files batched in
    one query); grid hot paths page with :func:`count_media_in_dataset` +
    :func:`media_in_dataset_page` instead.

    Parameters
    ----------
    dataset_id : int
        The dataset to list.
    quality_metric_selected : str, optional
        The metric each dict's quality badge should reflect (see
        :func:`src.sqlite_store.media._media_dicts`).

    Returns
    -------
    list of dict
        One dict per linked media (see :func:`_media_dict`) plus ``hidden``
        and ``repeats`` (the deploy repeat count), ordered by file name.
    """
    return _dataset_media_dicts(
        _query_all(_DATASET_MEDIA_SELECT, (dataset_id,)),
        quality_metric_selected=quality_metric_selected,
    )


def count_media_in_dataset(
    dataset_id: int, media_id_filter=None, media_type=None
) -> int:
    """Return how many media a dataset links (no disk access).

    ``media_id_filter`` optionally restricts the count to a subset of media
    (the Caption tab's review filter); an empty collection means "none".
    ``media_type`` restricts it to images or videos (the Datasets grid's
    "Type" filter).
    """
    if media_id_filter is not None and not media_id_filter:
        return 0
    filter_sql, filter_params = _media_id_filter_sql(media_id_filter)
    type_sql, type_params = _media_type_sql(media_type)
    row = _query_one(
        "SELECT COUNT(*) AS n "
        "FROM dataset_media dm JOIN media m ON m.id = dm.media_id "
        "WHERE dm.dataset_id = ? AND m.deleted_at IS NULL"
        + filter_sql
        + type_sql,
        (dataset_id, *filter_params, *type_params),
    )
    return row["n"] if row else 0


def media_in_dataset_page(  # pylint: disable=too-many-arguments
    dataset_id: int,
    offset: int,
    limit: int,
    quality_metric_selected=None,
    media_id_filter=None,
    media_type=None,
    sort=None,
    caption_type=None,
) -> list:
    """Return one page of a dataset's media as dicts (file-name order).

    Only the returned rows have their effective file resolved (a disk stat
    per media), so paging a large dataset never stats every file — unlike
    :func:`media_in_dataset`. Backs the Caption tab's gallery.

    ``quality_metric_selected`` selects which metric each card's quality
    badge reflects (see :func:`src.sqlite_store.media._media_dicts`).
    ``media_id_filter`` optionally restricts the page to a subset of media
    (the review filter); an empty collection yields no rows. ``media_type``
    restricts it to images or videos (the Datasets grid's "Type" filter).
    ``sort`` is one of the ``SORT_*`` constants, or None for the grid's own
    file-name order (see :func:`_dataset_media_order`) — the ranking runs in
    SQL because the grid pages in the database, so a page must already be
    the right slice of the *whole* dataset. ``caption_type`` is only read by
    the caption-score sorts, which rank on the score of the caption of that
    type this dataset shows.
    """
    if media_id_filter is not None and not media_id_filter:
        return []
    filter_sql, filter_params = _media_id_filter_sql(media_id_filter)
    type_sql, type_params = _media_type_sql(media_type)
    join, order, sort_params = _dataset_media_order(
        sort,
        quality_metric_selected,
        dataset_id=dataset_id,
        caption_type=caption_type,
    )
    query = (
        _DATASET_MEDIA_HEAD
        + join
        + _DATASET_MEDIA_TAIL
        + filter_sql
        + type_sql
        + order
        + " LIMIT ? OFFSET ?"
    )
    return _dataset_media_dicts(
        _query_all(
            query,
            (
                *sort_params,
                dataset_id,
                *filter_params,
                *type_params,
                int(limit),
                int(offset),
            ),
        ),
        quality_metric_selected=quality_metric_selected,
    )


def media_ids_in_dataset(dataset_id: int) -> set:
    """Return the set of media ids linked to a dataset."""
    rows = _query_all(
        "SELECT media_id FROM dataset_media WHERE dataset_id = ?",
        (dataset_id,),
    )
    return {row["media_id"] for row in rows}


def dataset_media_hidden_flags(dataset_id: int) -> dict:
    """Return ``{media_id: hidden}`` for every live media of a dataset.

    One query, no disk access — unlike :func:`media_in_dataset`, which
    stats each media's effective file. Backs the Balance tab, which needs
    the whole dataset's ids (and whether the user hid each entry) to bucket
    its captions without materializing a single file path.
    """
    rows = _query_all(
        "SELECT dm.media_id AS media_id, dm.hidden AS hidden "
        "FROM dataset_media dm JOIN media m ON m.id = dm.media_id "
        "WHERE dm.dataset_id = ? AND m.deleted_at IS NULL",
        (int(dataset_id),),
    )
    return {row["media_id"]: bool(row["hidden"]) for row in rows}


def is_media_in_dataset(dataset_id: int, media_id: int) -> bool:
    """Return whether a media is linked to a dataset."""
    return (
        _query_one(
            "SELECT 1 FROM dataset_media "
            "WHERE dataset_id = ? AND media_id = ?",
            (dataset_id, media_id),
        )
        is not None
    )


def _dataset_pending(dataset_id: int, missing_sql: str, params) -> list:
    """Return a dataset's live, visible images missing some computation.

    Shared body of the two dataset-scoped "pending" readers the quality
    report runs on. Mirrors the library-scoped
    :func:`src.sqlite_store.media.media_pending_score` filters (live, not
    hidden, not discarded) and adds the dataset link plus its own
    ``dataset_media.hidden`` flag — a media hidden inside the dataset is
    never deployed, so it is never trained on and never evaluated. Videos
    are excluded: every visual analysis of the report is image-only.
    """
    placeholders = ", ".join("?" for _ in _VIDEO_EXTS)
    where = [
        "m.deleted_at IS NULL",
        "m.hidden = 0",
        "m.discarded_at IS NULL",
        f"lower(m.file_extension) NOT IN ({placeholders})",
        "dm.hidden = 0",
    ]
    query_params = [dataset_id, *_VIDEO_EXTS]
    if missing_sql:
        where.append(missing_sql)
        query_params.extend(params)
    rows = _query_all(
        "SELECT m.* FROM media m "
        "JOIN dataset_media dm ON dm.media_id = m.id "
        "WHERE dm.dataset_id = ? AND "
        + " AND ".join(where)
        + " ORDER BY m.id",
        query_params,
    )
    return _media_dicts(rows)


def dataset_media_pending_score(
    dataset_id: int, metric_id: str, force: bool = False
) -> list:
    """Return the dataset images a quality report must still score.

    Parameters
    ----------
    dataset_id : int
        The dataset being evaluated.
    metric_id : str
        The :data:`src.quality.QUALITY_METRICS` key to score with.
    force : bool, optional
        When true every image is returned (a full re-score); otherwise
        only those with no ``media_quality`` row for ``metric_id`` yet, so
        a repeat evaluation only computes what it is missing.

    Returns
    -------
    list of dict
        The matching media as :func:`_media_dict` dicts, oldest first.
    """
    if force:
        return _dataset_pending(dataset_id, "", ())
    return _dataset_pending(
        dataset_id,
        "m.id NOT IN (SELECT media_id FROM media_quality "
        "WHERE metric_id = ?)",
        (metric_id,),
    )


def dataset_media_pending_embedding(
    dataset_id: int, model_id: str, force: bool = False
) -> list:
    """Return the dataset images a quality report must still embed.

    Same shape and filters as :func:`dataset_media_pending_score`, for the
    DINOv2 stage of the run (see :data:`src.embeddings.MODEL_ID`).
    """
    if force:
        return _dataset_pending(dataset_id, "", ())
    return _dataset_pending(
        dataset_id,
        "m.id NOT IN (SELECT media_id FROM media_embedding "
        "WHERE model_id = ?)",
        (model_id,),
    )


def get_or_create_triggerword(name: str) -> int:
    """Return the id of a trigger word, creating it if absent."""
    name = (name or "").strip()
    row = _query_one("SELECT id FROM triggerword WHERE name = ?", (name,))
    if row is not None:
        return row["id"]
    return _write("INSERT INTO triggerword (name) VALUES (?)", (name,))


def add_triggerword_to_dataset(dataset_id: int, name: str) -> int:
    """Attach a trigger word (by name) to a dataset; return the link id."""
    triggerword_id = get_or_create_triggerword(name)
    with closing(db.connect()) as conn:
        with conn:
            conn.execute(
                "INSERT OR IGNORE INTO dataset_triggerword "
                "(dataset_id, triggerword_id) VALUES (?, ?)",
                (dataset_id, triggerword_id),
            )
            row = conn.execute(
                "SELECT id FROM dataset_triggerword "
                "WHERE dataset_id = ? AND triggerword_id = ?",
                (dataset_id, triggerword_id),
            ).fetchone()
    return row["id"]


def remove_triggerword_from_dataset(
    dataset_id: int, triggerword_id: int
) -> None:
    """Detach a trigger word from a dataset (the word itself is kept)."""
    with closing(db.connect()) as conn:
        with conn:
            conn.execute(
                "DELETE FROM dataset_triggerword "
                "WHERE dataset_id = ? AND triggerword_id = ?",
                (dataset_id, triggerword_id),
            )


def dataset_triggerwords(dataset_id: int) -> list:
    """Return a dataset's trigger words in attachment order.

    Returns
    -------
    list of sqlite3.Row
        Rows with ``triggerword_id`` and ``name``, oldest attachment first.
    """
    return _query_all(
        "SELECT t.id AS triggerword_id, t.name AS name "
        "FROM dataset_triggerword dt "
        "JOIN triggerword t ON t.id = dt.triggerword_id "
        "WHERE dt.dataset_id = ? ORDER BY dt.id",
        (dataset_id,),
    )


def triggerword_prefix(dataset_id: int) -> str:
    """Return the export prefix for a dataset's trigger words.

    Each word is emitted as ``"<name>. "`` in attachment order, so two words
    ``xbl1`` and ``xbl2`` yield ``"xbl1. xbl2. "``. The prefix is applied at
    export time only — it is never stored in a revision's content.
    """
    words = dataset_triggerwords(dataset_id)
    return "".join(f"{row['name']}. " for row in words)
