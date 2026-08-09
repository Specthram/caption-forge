"""Repository of the Balance tab's family tree (one blob per dataset).

The tree holds *tag names* and is dataset-level configuration, always read
and written whole, so it lives as a single JSON blob (``dataset_tag_balance_
group``) rather than as a pair of relational tables. The matching and the
solver are not here: they belong to :mod:`src.balance`.
"""

import json

from src.sqlite_store.base import _query_one, _write


def get_tag_balance_groups(dataset_id: int) -> list:
    """Return a dataset's family tree, or an empty list when it has none.

    Returns
    -------
    list of dict
        The nodes as stored, in the order the user arranged them. A blob
        written by an older shape is tolerated: :func:`src.balance.
        normalize_tree` reads only the keys it knows.
    """
    row = _query_one(
        "SELECT payload FROM dataset_tag_balance_group WHERE dataset_id = ?",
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


def set_tag_balance_groups(dataset_id: int, groups) -> None:
    """Replace a dataset's family tree (a list of nested dicts)."""
    _write(
        "INSERT INTO dataset_tag_balance_group (dataset_id, payload) "
        "VALUES (?, ?) "
        "ON CONFLICT (dataset_id) DO UPDATE SET "
        "payload = excluded.payload, updated_at = datetime('now')",
        (int(dataset_id), json.dumps(list(groups))),
    )


def delete_tag_balance_groups(dataset_id: int) -> None:
    """Drop a dataset's family tree (the tab's "start over")."""
    _write(
        "DELETE FROM dataset_tag_balance_group WHERE dataset_id = ?",
        (int(dataset_id),),
    )
