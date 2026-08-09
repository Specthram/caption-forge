"""Repository of the deploy list, the deploy target and the deploy history.

The *list* is opt-in: only datasets carrying ``deploy_enabled`` show up on
the Deploy page, and undeploying one takes it back off. The *target* is the
handful of per-dataset choices a write reads (target path, repeats layout,
resize, caption type, split, prune) — plain columns on ``dataset``. The
*history* is one ``deploy_run`` row per write, kept so the Deploy panel can
say what the last few runs did; nothing else reads it, and only the newest
handful is ever returned.

The writing itself is not here: it belongs to :mod:`src.deploy`.
"""

from contextlib import closing

from src import db
from src.sqlite_store.base import _query_all, _query_one

#: The repeats layouts a dataset may be set to (see :mod:`src.deploy`).
LAYOUTS = ("folders", "copies")

#: How many past runs a dataset's panel shows.
RUN_HISTORY = 6

#: A run that did what it said, and one that removed more than it wrote.
STATUS_DONE = "done"
STATUS_WARN = "warn"


def list_deploy_datasets() -> list:
    """Return the datasets on the deploy list, ordered by name.

    The opt-in roll the Deploy page draws its tiles from; a dataset that was
    never added, or was undeployed, is simply not in it.
    """
    return _query_all(
        "SELECT * FROM dataset WHERE deploy_enabled = 1 ORDER BY name"
    )


def set_deploy_enabled(dataset_id: int, enabled: bool) -> None:
    """Put a dataset on the deploy list, or take it back off."""
    with closing(db.connect()) as conn:
        with conn:
            conn.execute(
                "UPDATE dataset SET deploy_enabled = ?, "
                "updated_at = datetime('now') WHERE id = ?",
                (int(bool(enabled)), int(dataset_id)),
            )


def dataset_caption_counts(caption_type_id: int) -> dict:
    """Return ``{dataset_id: {"media", "uncaptioned"}}`` in one query.

    What the "add a dataset" picker shows beside a name — how much is in it,
    and how much of it would be skipped for having nothing to write. The
    effective revision is resolved exactly like
    :func:`src.sqlite_store.captions.dataset_captions_bulk` (the dataset's
    pinned revision when set, else the caption's head).
    """
    rows = _query_all(
        "SELECT dm.dataset_id AS dataset_id, COUNT(*) AS media, "
        "SUM(CASE WHEN TRIM(COALESCE(r.content, '')) = '' THEN 1 ELSE 0 END) "
        "AS uncaptioned "
        "FROM dataset_media dm "
        "LEFT JOIN caption c "
        "ON c.media_id = dm.media_id AND c.caption_type_id = ? "
        "LEFT JOIN dataset_caption dc "
        "ON dc.caption_id = c.id AND dc.dataset_id = dm.dataset_id "
        "LEFT JOIN caption_revision r ON r.id = COALESCE("
        "CASE WHEN dc.mode = 'pinned' THEN dc.revision_id END, "
        "c.head_revision_id) "
        "GROUP BY dm.dataset_id",
        (int(caption_type_id),),
    )
    return {
        row["dataset_id"]: {
            "media": int(row["media"] or 0),
            "uncaptioned": int(row["uncaptioned"] or 0),
        }
        for row in rows
    }


def get_deploy_target(dataset_id: int) -> dict:
    """Return a dataset's deploy target.

    Returns
    -------
    dict
        ``{"target", "layout", "resolution", "caption_type", "split",
        "prune", "deployed"}`` — ``target`` empty means "use the dataset
        name" as the folder, ``caption_type`` empty means "whatever the
        workspace is showing". Defaults come back for a dataset that does not
        exist.
    """
    row = _query_one(
        "SELECT deploy_name, deploy_layout, deploy_resolution, "
        "deploy_caption_type, deploy_split_audio, deploy_prune, "
        "deploy_enabled FROM dataset WHERE id = ?",
        (int(dataset_id),),
    )
    if row is None:
        return {
            "target": "",
            "layout": LAYOUTS[0],
            "resolution": 0,
            "caption_type": "",
            "split": False,
            "prune": True,
            "deployed": False,
        }
    layout = row["deploy_layout"]
    return {
        "target": row["deploy_name"] or "",
        "layout": layout if layout in LAYOUTS else LAYOUTS[0],
        "resolution": max(0, int(row["deploy_resolution"] or 0)),
        "caption_type": row["deploy_caption_type"] or "",
        "split": bool(row["deploy_split_audio"]),
        "prune": bool(row["deploy_prune"]),
        "deployed": bool(row["deploy_enabled"]),
    }


def set_deploy_target(dataset_id: int, **fields) -> None:
    """Patch a dataset's deploy target; unnamed fields are left alone.

    Parameters
    ----------
    dataset_id : int
        The dataset to write.
    **fields
        Any of ``target``, ``layout``, ``resolution``, ``caption_type``,
        ``split``, ``prune``.
    """
    columns = {
        "target": ("deploy_name", lambda value: str(value or "").strip()),
        "layout": (
            "deploy_layout",
            lambda value: value if value in LAYOUTS else LAYOUTS[0],
        ),
        "resolution": (
            "deploy_resolution",
            lambda value: max(0, int(value or 0)),
        ),
        "caption_type": (
            "deploy_caption_type",
            lambda value: str(value or "").strip(),
        ),
        "split": ("deploy_split_audio", lambda value: int(bool(value))),
        "prune": ("deploy_prune", lambda value: int(bool(value))),
    }
    sets, values = [], []
    for name, value in fields.items():
        if name not in columns or value is None:
            continue
        column, cast = columns[name]
        sets.append(f"{column} = ?")
        values.append(cast(value))
    if not sets:
        return
    with closing(db.connect()) as conn:
        with conn:
            conn.execute(
                f"UPDATE dataset SET {', '.join(sets)}, "
                "updated_at = datetime('now') WHERE id = ?",
                (*values, int(dataset_id)),
            )


def log_deploy_run(dataset_id: int, summary: str, status: str) -> None:
    """Record one deploy (or undeploy) in the dataset's history."""
    with closing(db.connect()) as conn:
        with conn:
            conn.execute(
                "INSERT INTO deploy_run (dataset_id, summary, status) "
                "VALUES (?, ?, ?)",
                (
                    int(dataset_id),
                    str(summary),
                    status if status == STATUS_WARN else STATUS_DONE,
                ),
            )


def deploy_runs(dataset_id: int, limit: int = RUN_HISTORY) -> list:
    """Return a dataset's most recent runs, newest first."""
    rows = _query_all(
        "SELECT summary, status, created_at FROM deploy_run "
        "WHERE dataset_id = ? ORDER BY id DESC LIMIT ?",
        (int(dataset_id), max(1, int(limit))),
    )
    return [
        {
            "summary": row["summary"],
            "status": row["status"],
            "at": row["created_at"],
        }
        for row in rows
    ]


def last_deploy_run(dataset_id: int) -> dict | None:
    """Return a dataset's most recent run, or None when it never ran."""
    runs = deploy_runs(dataset_id, 1)
    return runs[0] if runs else None
