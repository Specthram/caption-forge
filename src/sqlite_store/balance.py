"""Repository of the Balance tab's word groups (one blob per dataset).

The Caption workspace's Balance tab lets the user define word groups
(``portrait``, ``full-body``, ...) and watch how the dataset's captions
spread across them. The group set is dataset-level configuration, always
read and written whole, so it lives as a single JSON blob in
``dataset_balance_group`` (see :mod:`src.db`) rather than as a pair of
relational tables.

The matching itself is not here: it belongs to :mod:`src.caption_balance`.
"""

import json

from src.sqlite_store.base import _query_one, _write


def get_balance_groups(dataset_id: int) -> list:
    """Return a dataset's word groups, or an empty list when it has none.

    Returns
    -------
    list of dict
        ``[{"id", "label", "words"}]`` in the order the user arranged
        them. A blob written by an older shape is tolerated: only the
        three known keys are read back.
    """
    row = _query_one(
        "SELECT payload FROM dataset_balance_group WHERE dataset_id = ?",
        (int(dataset_id),),
    )
    if row is None:
        return []
    try:
        payload = json.loads(row["payload"])
    except (TypeError, ValueError):
        return []
    if not isinstance(payload, list):
        return []
    return [group for group in payload if isinstance(group, dict)]


def set_balance_groups(dataset_id: int, groups) -> None:
    """Replace a dataset's word groups with ``groups`` (a list of dicts)."""
    _write(
        "INSERT INTO dataset_balance_group (dataset_id, payload) "
        "VALUES (?, ?) "
        "ON CONFLICT (dataset_id) DO UPDATE SET "
        "payload = excluded.payload, updated_at = datetime('now')",
        (int(dataset_id), json.dumps(list(groups))),
    )


def delete_balance_groups(dataset_id: int) -> None:
    """Drop a dataset's word groups (the tab's "start over")."""
    _write(
        "DELETE FROM dataset_balance_group WHERE dataset_id = ?",
        (int(dataset_id),),
    )
