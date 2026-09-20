"""Caption version trees: pick, branch, delete and bulk versioning.

The read/write engine behind the Caption tab's "⑂ Versions" overlay. It
turns the append-only revision model of :mod:`src.sqlite_store.captions`
(a ``caption_revision`` chain per media + type, a shared ``head``, and a
per-dataset ``follow``/``pinned`` assignment) into something directly
manipulable: a labelled tree per media, and the operations that move the
head, freeze one dataset, start a sub-tree or drop superseded history.

Nothing here is per-card work: every reader takes a whole page of media and
resolves it with a fixed number of queries, like the caption grid it opens
from. The virtual :data:`src.storage.TAGS_TYPE` has no revision at all, so
every entry point refuses it rather than inventing an empty history.
"""

from src import storage
from src import sqlite_store as store

#: Provenance tags written into ``caption_revision.source``. The overlay
#: colours a badge per value; a revision written before the column existed
#: carries NULL and reads as "unknown".
SOURCES = ("manual", "vlm", "review", "replace", "branch", "deploy")

#: The bulk operations the overlay offers over a checked selection.
BULK_ACTIONS = (
    "follow_head",
    "pin_current",
    "rollback",
    "branch",
    "prune",
)


def _letter(index: int) -> str:
    """Return the sibling suffix of a sub-tree: a, b, … z, aa, ab, …."""
    label = ""
    index += 1
    while index > 0:
        index, remainder = divmod(index - 1, 26)
        label = chr(ord("a") + remainder) + label
    return label


def _main_chain(by_id: dict, head_id) -> list:
    """Return the head's ancestry, oldest first — the trunk of the tree.

    Walks ``parent_revision_id`` back from the head. A pruned ancestry stops
    the walk early (the chain then starts at the oldest revision still
    reachable), and the ``seen`` guard makes a corrupted cycle terminate
    instead of hanging.
    """
    chain = []
    seen = set()
    current = head_id
    while current in by_id and current not in seen:
        seen.add(current)
        chain.append(current)
        current = by_id[current]["parent_revision_id"]
    chain.reverse()
    return chain


def _label_nodes(revisions: list, head_id) -> dict:
    """Return ``{revision_id: (label, depth, parent_label)}`` for a caption.

    The trunk — the head and its ancestors — is numbered ``r1``, ``r2``, …
    oldest first. Anything else is a sub-tree node, named after its parent
    (``r2·a``, ``r2·b``) and indented one level deeper. A node whose parent
    was pruned away keeps its own number and reports no parent label, which
    is how the overlay says "branched from a deleted version".
    """
    ordered = sorted(revisions, key=lambda row: row["id"])
    by_id = {row["id"]: row for row in ordered}
    chain = _main_chain(by_id, head_id)
    trunk = {rev_id: index + 1 for index, rev_id in enumerate(chain)}
    resolved: dict = {}
    children_seen: dict = {}
    for position, row in enumerate(ordered, start=1):
        rev_id = row["id"]
        if rev_id in trunk:
            resolved[rev_id] = (f"r{trunk[rev_id]}", 0, None)
            continue
        parent = resolved.get(row["parent_revision_id"])
        if parent is None:
            # The parent is gone (pruned) or unknown: the node keeps its own
            # position, and the overlay shows it as an orphaned sub-tree.
            depth = 1 if row["source"] == "branch" else 0
            resolved[rev_id] = (f"r{position}", depth, None)
            continue
        rank = children_seen.get(row["parent_revision_id"], 0)
        children_seen[row["parent_revision_id"]] = rank + 1
        resolved[rev_id] = (
            f"{parent[0]}·{_letter(rank)}",
            parent[1] + 1,
            parent[0],
        )
    return resolved


def _caption_rows(media_ids: list, caption_type: str) -> dict:
    """Return ``{media_id: caption row}`` for a page of media, one query."""
    type_id = store.get_or_create_caption_type(caption_type)
    return {
        row["media_id"]: row
        for row in store.captions_for_type_bulk(media_ids, type_id)
    }


def _is_pinned(assignment) -> bool:
    """Return whether a dataset froze a caption on an explicit revision.

    Pinning at what is currently the head still counts: the point of the pin
    is that the head may move on without the dataset following.
    """
    return bool(
        assignment is not None
        and assignment["mode"] == "pinned"
        and assignment["revision_id"]
    )


def _effective_id(caption, assignment):
    """Return the revision a dataset shows, from already-read rows."""
    if _is_pinned(assignment):
        return assignment["revision_id"]
    return caption["head_revision_id"]


def _prunable_ids(revisions: list, head_id, pins: dict) -> list:
    """Return the revisions that are neither the head nor pinned anywhere.

    The same condition :func:`src.sqlite_store.prune_unused_revisions` runs
    in SQL, evaluated on rows already in hand so a page of media costs no
    extra query.
    """
    return [
        row["id"]
        for row in revisions
        if row["id"] != head_id and not pins.get(row["id"])
    ]


def overview(dataset_id: int, keys, caption_type: str) -> list:
    """Return the overlay's media list for a page of the caption grid.

    Parameters
    ----------
    dataset_id : int
        The dataset the overlay acts for.
    keys : list
        The media keys shown by the grid, in grid order.
    caption_type : str
        The caption type being versioned (never the virtual tags type).

    Returns
    -------
    list
        One dict per key: ``{key, versions, state, pinned, head_label,
        effective_label, can_rollback, prunable}``. ``state`` is ``"none"``
        (no caption yet), ``"follow"``, ``"pinned"`` or ``"branch"`` (pinned
        on a sub-tree node) — the colour of the row's state dot.
    """
    keys = [str(key) for key in keys]
    if caption_type == storage.TAGS_TYPE or not keys:
        return []
    media_ids = [int(key) for key in keys]
    captions = _caption_rows(media_ids, caption_type)
    caption_ids = [row["id"] for row in captions.values()]
    revisions = store.revisions_bulk(caption_ids)
    assignments = store.dataset_caption_bulk(dataset_id, caption_ids)
    pins = store.revision_pins_bulk(caption_ids)
    items = []
    for key in keys:
        caption = captions.get(int(key))
        if caption is None:
            items.append(_empty_row(key))
            continue
        rows = revisions.get(caption["id"], [])
        head_id = caption["head_revision_id"]
        labels = _label_nodes(rows, head_id)
        assignment = assignments.get(caption["id"])
        effective = _effective_id(caption, assignment)
        current = {row["id"]: row for row in rows}.get(effective)
        pinned = _is_pinned(assignment)
        depth = labels.get(effective, ("", 0, None))[1]
        items.append(
            {
                "key": key,
                "versions": len(rows),
                "state": _state(rows, pinned, depth),
                "pinned": pinned,
                "head_label": labels.get(head_id, ("", 0, None))[0],
                "effective_label": labels.get(effective, ("", 0, None))[0],
                "can_rollback": (
                    current is not None
                    and current["parent_revision_id"] is not None
                ),
                "prunable": len(_prunable_ids(rows, head_id, pins)),
            }
        )
    return items


def _empty_row(key: str) -> dict:
    """Return the overview row of a media with no caption of this type."""
    return {
        "key": key,
        "versions": 0,
        "state": "none",
        "pinned": False,
        "head_label": "",
        "effective_label": "",
        "can_rollback": False,
        "prunable": 0,
    }


def _state(rows: list, pinned: bool, depth: int) -> str:
    """Return the row's state key from its revisions and its assignment."""
    if not rows:
        return "none"
    if not pinned:
        return "follow"
    return "branch" if depth > 0 else "pinned"


def tree(dataset_id: int, key: str, caption_type: str) -> dict:
    """Return one media's full version tree, newest node first.

    Returns
    -------
    dict
        ``{key, versions, head_id, head_text, effective_id,
        effective_label, pinned, nodes}``. Each node carries its label,
        depth, alias, provenance, message, scores, pin chips and the flags
        the cards render (``is_head``, ``is_effective``, ``prunable``).
        ``versions`` is 0 for a media with no caption yet.
    """
    if caption_type == storage.TAGS_TYPE or not key:
        return _empty_tree(key)
    media_id = int(key)
    caption = _caption_rows([media_id], caption_type).get(media_id)
    if caption is None:
        return _empty_tree(key)
    rows = store.revisions_bulk([caption["id"]]).get(caption["id"], [])
    head_id = caption["head_revision_id"]
    labels = _label_nodes(rows, head_id)
    pins = store.revision_pins_bulk([caption["id"]])
    assignment = store.get_dataset_caption(dataset_id, caption["id"])
    effective = _effective_id(caption, assignment)
    scores = store.caption_scores_bulk([row["id"] for row in rows])
    head_row = next((row for row in rows if row["id"] == head_id), None)
    nodes = [
        _node(row, labels, head_id, effective, pins, scores) for row in rows
    ]
    return {
        "key": key,
        "versions": len(rows),
        "head_id": head_id,
        "head_text": head_row["content"] if head_row else "",
        "effective_id": effective,
        "effective_label": labels.get(effective, ("", 0, None))[0],
        "pinned": _is_pinned(assignment),
        "nodes": nodes,
    }


def _empty_tree(key: str) -> dict:
    """Return the tree payload of a media with nothing to version."""
    return {
        "key": str(key or ""),
        "versions": 0,
        "head_id": None,
        "head_text": "",
        "effective_id": None,
        "effective_label": "",
        "pinned": False,
        "nodes": [],
    }


def _node(row, labels: dict, head_id, effective, pins: dict, scores) -> dict:
    """Return one version card's payload from a revision row."""
    label, depth, parent_label = labels.get(row["id"], ("", 0, None))
    node_pins = pins.get(row["id"], [])
    by_kind = scores.get(row["id"], {})
    return {
        "id": row["id"],
        "label": label,
        "depth": depth,
        "parent_label": parent_label,
        "alias": row["alias"] or "",
        "source": row["source"] or "",
        "message": row["message"] or "",
        "created_at": row["created_at"],
        "text": row["content"] or "",
        "is_head": row["id"] == head_id,
        "is_effective": row["id"] == effective,
        "pins": node_pins,
        "prunable": row["id"] != head_id and not node_pins,
        "scores": {
            kind: by_kind[kind]["score"] if kind in by_kind else None
            for kind in ("siglip2", "clip", "blip")
        },
    }


def _require_caption(key: str, caption_type: str):
    """Return the caption row of a media + type, or None."""
    if caption_type == storage.TAGS_TYPE or not key:
        return None
    type_id = store.get_or_create_caption_type(caption_type)
    return store.get_caption(int(key), type_id)


def set_head(revision_id: int) -> bool:
    """Point a caption's shared head at one of its revisions.

    Every dataset that follows the head switches to that text; a pinned
    dataset keeps what it froze. Returns whether the revision existed.
    """
    revision = store.get_revision(revision_id)
    if revision is None:
        return False
    store.set_head_revision(revision["caption_id"], revision_id)
    return True


def set_pin(
    dataset_id: int, key: str, caption_type: str, revision_id=None
) -> bool:
    """Freeze one dataset on a revision, or release it back to the head.

    ``revision_id`` None means "follow the head again". Returns whether a
    caption existed to assign.
    """
    caption = _require_caption(key, caption_type)
    if caption is None:
        return False
    if revision_id is None:
        store.set_dataset_caption(dataset_id, caption["id"], "follow", None)
    else:
        store.set_dataset_caption(
            dataset_id, caption["id"], "pinned", revision_id
        )
    return True


def branch(dataset_id: int, revision_id: int, label: str = None) -> int | None:
    """Start a sub-tree at a revision and pin the dataset to it.

    The new node copies the text of ``revision_id`` (a branch is a starting
    point, not an edit) and ``label`` names it. Returns the new revision id,
    or None when the revision is gone.
    """
    revision = store.get_revision(revision_id)
    if revision is None:
        return None
    return store.branch_revision(
        dataset_id, revision["caption_id"], revision_id, label
    )


def set_alias(revision_id: int, alias: str) -> bool:
    """Name a revision, or clear its name with an empty ``alias``."""
    if store.get_revision(revision_id) is None:
        return False
    store.set_revision_alias(revision_id, alias)
    return True


def delete(revision_id: int) -> bool:
    """Delete a revision, reattaching its children to its parent.

    Refused (False) for the head of a caption or a revision a dataset points
    at — the overlay disables the button for those, this is the guard behind
    it.
    """
    return store.delete_revision(revision_id)


def bulk(
    dataset_id: int,
    keys,
    caption_type: str,
    action: str,
    label: str = None,
) -> dict:
    """Apply one version operation to a checked selection of media.

    Parameters
    ----------
    dataset_id : int
        The dataset every pin is written for — the operations never touch
        what another dataset points at (except ``follow_head`` releasing
        this one's pins, and ``prune`` dropping history nothing reads).
    keys : list
        The checked media keys.
    caption_type : str
        The caption type being versioned.
    action : str
        One of :data:`BULK_ACTIONS`.
    label : str, optional
        The sub-tree name, for ``branch``.

    Returns
    -------
    dict
        ``{"affected": n}`` — media touched, or revisions removed for
        ``prune``.

    Raises
    ------
    ValueError
        On an unknown ``action``.
    """
    if action not in BULK_ACTIONS:
        raise ValueError(f"unknown bulk action {action!r}")
    keys = [str(key) for key in keys]
    if caption_type == storage.TAGS_TYPE or not keys:
        return {"affected": 0}
    media_ids = [int(key) for key in keys]
    captions = _caption_rows(media_ids, caption_type)
    caption_ids = [row["id"] for row in captions.values()]
    if action == "prune":
        return {"affected": store.prune_unused_revisions(caption_ids)}
    assignments = store.dataset_caption_bulk(dataset_id, caption_ids)
    affected = 0
    for caption in captions.values():
        assignment = assignments.get(caption["id"])
        if _apply_bulk(dataset_id, caption, assignment, action, label):
            affected += 1
    return {"affected": affected}


def _rollback(dataset_id: int, caption_id: int, effective: int) -> bool:
    """Pin the dataset one version back; False when there is no parent."""
    revision = store.get_revision(effective)
    parent = revision["parent_revision_id"] if revision else None
    if parent is None:
        return False
    store.set_dataset_caption(dataset_id, caption_id, "pinned", parent)
    return True


def _apply_bulk(dataset_id, caption, assignment, action, label) -> bool:
    """Run one bulk action on one caption; return whether it changed it."""
    caption_id = caption["id"]
    effective = _effective_id(caption, assignment)
    if action == "follow_head":
        if not _is_pinned(assignment):
            return False
        store.set_dataset_caption(dataset_id, caption_id, "follow", None)
        return True
    if effective is None:
        return False
    if action == "rollback":
        return _rollback(dataset_id, caption_id, effective)
    if action == "pin_current":
        store.set_dataset_caption(dataset_id, caption_id, "pinned", effective)
        return True
    store.branch_revision(dataset_id, caption_id, effective, label)
    return True
