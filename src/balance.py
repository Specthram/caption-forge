"""Tag balance of a dataset: the family tree, its exposure and the solver.

The user describes the dataset as a **family tree** — ``woman`` →
``portrait`` → ``smiling``, at any depth — and the Balance tab shows how the
media spread across it against an optional target per family. The rules are
deliberately literal, so a count is always explainable:

* a **word** is a tag name: it matches a media, case-insensitively, when the
  media carries exactly that tag. No caption is ever read;
* a family matches a media when **any** of its words does — or **all** of
  them, when the family is switched to :data:`MODE_ALL`; a family with no
  word matches nothing either way;
* a family may also carry **negative** words, which throw a media back out:
  ``any`` excludes on the first one that matches, ``all`` only when every one
  does. The exclusion is applied after the positive rule, never before;
* a sub-family **inherits** by default: it counts inside its parent's media
  and reuses its excludes and any/all modes. Its own words then *narrow* the
  parent; until it has any, it matches on the parent's. **Detach** it and it
  matches the whole dataset instead, with its target read as a percentage of
  the dataset.

Siblings may overlap (a media matching two of them counts in both); the
overlap is reported as a number, not as a bucket. What no root family matches
is the "no match" rest.

What the tab really doses is **exposure**, not headcount: every media carries
a repeat count, and a family's exposure is the sum of the repeats of its
media. :func:`solve` derives those repeats from the targets by iterative
proportional fitting, so a family short of its target is simply shown more
often. The result is written back to ``dataset_media.repeats``, which is what
a deploy materialises — the trainer does no maths of its own.

The tree itself is dataset-level configuration stored by
:mod:`src.sqlite_store.balance`. Colours and geometry are not decided here:
the front-end derives them from the node order.
"""

import math

from src import sqlite_store as store
from src import storage

#: Node key of the media no root family matched.
NO_MATCH_KEY = "none"

#: Label the "no match" row carries in the legend and on a tile.
NO_MATCH_LABEL = "no match"

#: What joins a node's ancestors in a title ("woman / portrait").
PATH_SEPARATOR = " / "

#: How a family combines its words: ANY (one is enough — spellings of the
#: same idea) or ALL (every one must be present — a conjunction).
MODE_ANY = "any"
MODE_ALL = "all"
MODES = (MODE_ANY, MODE_ALL)

#: How deep the tree may go — a guard against a cyclic or absurd payload,
#: not a design limit (the UI never proposes anything close).
MAX_DEPTH = 12

#: Solver: how many sweeps over the targeted families, and how hard each one
#: pulls. A square root (α = 0.5) damps the correction so two families
#: sharing media converge instead of fighting each other.
SOLVER_SWEEPS = 40
SOLVER_DAMPING = 0.5

#: The floor a media's weight may reach — below 0.5 it rounds to zero, which
#: is how the solver drops a media out of the train set.
MIN_WEIGHT = 0.05

#: How many media the "most repeated" panel lists, and what makes one *hot*
#: (the dataset is thin there — the answer is more images, not more repeats).
MOST_REPEATED = 8
HOT_MEDIAN_FACTOR = 3
HOT_CAP_RATIO = 0.8


def normalize_tree(nodes, _depth: int = 1) -> list:
    """Return a stored blob as a clean family tree.

    Nodes without an id are dropped (a selection key must be stable); words
    are trimmed and de-duplicated case-insensitively, keeping the order the
    user typed them in. An empty family is kept: it is a family being
    written, and it simply matches nothing. A missing ``mode`` means
    :data:`MODE_ANY`, a missing ``inherit`` means "inherits" (the default a
    sub-family is created with), and a missing or unparseable ``target``
    means "no target".

    Parameters
    ----------
    nodes : iterable of dict
        The blob as stored (see :mod:`src.sqlite_store.balance`). A flat
        list of groups (the pre-hierarchy shape) reads as a tree of roots
        without children. ``_depth`` is the recursion guard, not API.

    Returns
    -------
    list of dict
        ``[{"id", "label", "words", "mode", "neg", "neg_mode", "inherit",
        "target", "children"}]``.
    """
    if _depth > MAX_DEPTH:
        return []
    cleaned = []
    seen_ids = set()
    for node in nodes or []:
        if not isinstance(node, dict):
            continue
        node_id = str(node.get("id") or "").strip()
        if not node_id or node_id in seen_ids:
            continue
        seen_ids.add(node_id)
        cleaned.append(
            {
                "id": node_id,
                "label": str(node.get("label") or "").strip(),
                "words": _clean_words(node.get("words")),
                "mode": _clean_mode(node.get("mode")),
                "neg": _clean_words(node.get("neg")),
                "neg_mode": _clean_mode(
                    node.get("neg_mode", node.get("negMode"))
                ),
                "inherit": node.get("inherit", True) is not False,
                "target": _clean_target(node.get("target")),
                "children": normalize_tree(node.get("children"), _depth + 1),
            }
        )
    return cleaned


def _clean_mode(mode) -> str:
    """Return a valid any/all mode, defaulting to :data:`MODE_ANY`."""
    value = str(mode or MODE_ANY).strip().lower()
    return value if value in MODES else MODE_ANY


def _clean_words(words) -> list:
    """Return the trimmed, case-insensitively de-duplicated word list."""
    kept = []
    seen = set()
    for word in words or []:
        text = str(word).strip()
        if not text or text.lower() in seen:
            continue
        seen.add(text.lower())
        kept.append(text)
    return kept


def _clean_target(target):
    """Return a target percentage as a float in 0-100, or None."""
    if target is None or target == "":
        return None
    try:
        value = float(str(target).strip().rstrip("%"))
    except (TypeError, ValueError):
        return None
    if math.isnan(value):
        return None
    return max(0.0, min(100.0, value))


def effective_node(node, parent=None) -> dict:
    """Return the rule a family really matches on.

    An inheriting sub-family reads as its parent *narrowed*: the parent's
    modes decide, its excludes still apply, and the family's own excludes are
    added to them. A root — or a detached sub-family — is its own rule,
    unchanged.

    Its **words** are the one place the two are not merged. Its own tags
    narrow the parent (``shapes`` → ``warm`` keeps the red and yellow shapes,
    not every shape *plus* everything red); adding the parent's tags to them
    would widen the family back to its parent, which is never what a
    sub-family is for. Until it has any of its own, though, the inherited
    tags are what it matches on — a sub-family that narrows by nothing *is*
    its parent, which is what the dashed chips on its card say.

    Parameters
    ----------
    node : dict
        A normalized node (see :func:`normalize_tree`).
    parent : dict, optional
        The node's parent, when it has one *and* inherits from it.

    Returns
    -------
    dict
        ``{"words", "mode", "neg", "neg_mode"}`` — what
        :func:`node_matches` reads.
    """
    if parent is None:
        return {
            "words": node["words"],
            "mode": node["mode"],
            "neg": node["neg"],
            "neg_mode": node["neg_mode"],
        }
    negatives = list(parent["neg"])
    lowered = {word.lower() for word in negatives}
    negatives += [word for word in node["neg"] if word.lower() not in lowered]
    return {
        "words": node["words"] or parent["words"],
        "mode": parent["mode"],
        "neg": negatives,
        "neg_mode": parent["neg_mode"],
    }


def node_matches(rule, tag_names) -> bool:
    """Return whether one media matches one family's own rule.

    The positive words decide first (``any`` / ``all``); the negative ones
    can then throw the media back out, under their own mode. The parent
    intersection is *not* applied here — see :func:`distribution`, which
    walks the tree.

    Parameters
    ----------
    rule : dict
        A node, or the effective rule :func:`effective_node` derived from
        one.
    tag_names : iterable of str
        The media's tag names.
    """
    words = rule["words"]
    if not words:
        return False
    tags = {str(name).strip().lower() for name in tag_names or []}

    def matched(candidates, mode: str) -> bool:
        """Whether a word list fires under its any/all mode."""
        hits = (word.strip().lower() in tags for word in candidates)
        return all(hits) if mode == MODE_ALL else any(hits)

    if not matched(words, rule["mode"]):
        return False
    negatives = rule["neg"]
    if negatives and matched(negatives, rule["neg_mode"]):
        return False
    return True


def solve(nodes, media_ids, max_repeats: int) -> dict:
    """Return ``{media_id: repeats}`` — how often each media is shown.

    Iterative proportional fitting over per-media weights. Every media
    starts at one; each sweep pushes the families that carry a target
    towards it by scaling the weights of their own media, damped so that
    families sharing media settle instead of oscillating.

    A target is a **share**, so only the ratios between weights carry
    meaning — the overall scale is free. That freedom is what makes the
    thing usable: a family holding most of the dataset can only be brought
    *down* to its target by shrinking, and shrinking alone would grind every
    one of its media to zero and empty the train set. Re-anchoring the
    smallest weight at one after each sweep keeps every ratio exactly as
    solved and lets the *rest* of the dataset rise instead. A family is
    therefore never deleted by a target it cannot reach — the deviation is
    reported and the curation panel says where the dataset is thin.

    The one exception is a target of **0%**, which reads as an explicit
    "drop this family": its media are held out of the re-anchoring, sink to
    the floor, and round to zero — the ×0 a deploy skips.

    Convergence is best effort: the caller reports the deviation actually
    reached, it is never promised.

    Parameters
    ----------
    nodes : list of dict
        The measured rows of :func:`distribution`, depth-first — each with
        its ``media_ids``, its ``pool_ids`` and its ``target``.
    media_ids : list of int
        Every media of the dataset, in any order.
    max_repeats : int
        The ceiling a media's repeat count may reach.

    Returns
    -------
    dict
        The repeat count of every media of the dataset.
    """
    targeted = [
        node
        for node in nodes
        if node["target"] is not None and node["media_ids"]
    ]
    dropped = {
        media_id
        for node in targeted
        if not node["target"]
        for media_id in node["media_ids"]
    }
    weights = {media_id: 1.0 for media_id in media_ids}
    for _ in range(SOLVER_SWEEPS):
        for node in targeted:
            pool = sum(weights[media_id] for media_id in node["pool_ids"])
            current = sum(weights[media_id] for media_id in node["media_ids"])
            if current <= 0 or pool <= 0:
                continue
            wanted = node["target"] / 100.0 * pool
            ratio = (wanted / current) ** SOLVER_DAMPING
            for media_id in node["media_ids"]:
                weights[media_id] = max(
                    MIN_WEIGHT,
                    min(max_repeats, weights[media_id] * ratio),
                )
        _reanchor(weights, dropped, max_repeats)
    # Half up, like the prototype — Python's own round() would send 2.5 to 2.
    return {
        media_id: min(max_repeats, int(weights[media_id] + 0.5))
        for media_id in media_ids
    }


def _reanchor(weights: dict, dropped: set, max_repeats: int) -> None:
    """Rescale every weight so the smallest one sits back at one.

    A uniform rescale leaves every share untouched — it only decides how
    many copies the *whole* solution is expressed in. Anchoring on the
    lightest media keeps the train set as small as the ratios allow, and
    keeps a family that a target pushed down from sliding into the floor.
    """
    kept = [
        weight
        for media_id, weight in weights.items()
        if media_id not in dropped
    ]
    anchor = min(kept, default=0.0)
    if anchor <= 0 or anchor == 1.0:
        return
    for media_id, weight in weights.items():
        weights[media_id] = max(MIN_WEIGHT, min(max_repeats, weight / anchor))


def distribution(
    dataset_id: int,
    tree=None,
    include_hidden: bool = False,
    persist: bool = True,
) -> dict:
    """Return how a dataset's media spread across its family tree.

    Reads the whole dataset in two queries and no disk access: the ids and
    hidden flags, then the tags. Cheap enough to be a plain synchronous
    route recomputed after every tag edit, which is what makes the tab live.

    Parameters
    ----------
    dataset_id : int
        The dataset to measure.
    tree : list of dict, optional
        The family tree; read from the dataset when omitted.
    include_hidden : bool
        Whether media the user hid in the dataset are counted (default
        no — the distribution then mirrors what a deploy would write).
    persist : bool
        Whether the solved repeat counts are written back to the dataset.
        The tab's own read writes them; a secondary read (the grid) does
        not, so one render never writes twice.

    Returns
    -------
    dict
        ``{"total", "hidden", "no_match", "no_match_media_ids", "overlaps",
        "exposure", "excluded", "out_of_tolerance", "tolerance",
        "max_repeats", "repeats", "most_repeated", "tree", "nodes"}``. Each
        node of the flattened depth-first ``nodes`` list is ``{"id",
        "label", "depth", "parent_id", "parent_label", "path", "count",
        "exposure", "parent_exposure", "target", "deviation",
        "within_tolerance", "detached", "children_sum", "sibling_index",
        "media_ids", "pool_ids"}``; ``deviation`` is the distance to the
        target in points of exposure, None when the family has no target.
    """
    tree = normalize_tree(
        store.get_tag_balance_groups(dataset_id) if tree is None else tree
    )
    settings = store.get_balance_settings(dataset_id)
    tolerance = settings["tolerance"]
    max_repeats = settings["max_repeats"]
    flags = store.dataset_media_hidden_flags(dataset_id)
    hidden = sum(1 for is_hidden in flags.values() if is_hidden)
    media_ids = sorted(
        media_id
        for media_id, is_hidden in flags.items()
        if include_hidden or not is_hidden
    )
    tags = _tags_of(media_ids)
    nodes: list = []
    overlaps = _walk(tree, media_ids, media_ids, tags, nodes, 1, None)
    repeats = solve(nodes, media_ids, max_repeats)
    exposure = sum(repeats.values())
    _measure(nodes, repeats, tolerance)
    if persist:
        store.set_media_repeats_bulk(dataset_id, repeats)
    matched_roots = {
        media_id
        for node in nodes
        if node["depth"] == 1
        for media_id in node["media_ids"]
    }
    no_match = [
        media_id for media_id in media_ids if media_id not in matched_roots
    ]
    return {
        "total": len(media_ids),
        "hidden": hidden,
        "no_match": len(no_match),
        "no_match_media_ids": no_match,
        "overlaps": overlaps,
        "exposure": exposure,
        "excluded": sum(1 for count in repeats.values() if count == 0),
        "out_of_tolerance": sum(
            1
            for node in nodes
            if node["deviation"] is not None and not node["within_tolerance"]
        ),
        "tolerance": tolerance,
        "max_repeats": max_repeats,
        "repeats": repeats,
        "most_repeated": most_repeated(
            dataset_id, nodes, repeats, max_repeats
        ),
        "tree": tree,
        "nodes": nodes,
    }


def _walk(branch, pool_ids, every_id, tags, out, depth, parent) -> int:
    """Append one level of families to ``out``; return the overlap count.

    An inheriting family keeps the media its parent already counts *and*
    that its own words match, so it can only ever narrow its parent; a
    detached one is measured against the whole dataset instead, and says so.
    """
    overlaps = 0
    seen: set = set()
    for index, node in enumerate(branch):
        detached = parent is not None and not node["inherit"]
        source = every_id if detached else pool_ids
        rule = effective_node(
            node, parent["node"] if parent and not detached else None
        )
        media_ids = [
            media_id
            for media_id in source
            if node_matches(rule, tags.get(media_id, ()))
        ]
        for media_id in media_ids:
            if media_id in seen:
                overlaps += 1
            seen.add(media_id)
        row = {
            "id": node["id"],
            "node": node,
            "label": node["label"] or "family",
            "depth": depth,
            "sibling_index": index,
            "parent_id": parent["id"] if parent else None,
            "parent_label": (
                None if detached or parent is None else parent["label"]
            ),
            "path": (parent["path"] if parent else [])
            + [node["label"] or "family"],
            "count": len(media_ids),
            "words": node["words"],
            "target": node["target"],
            "detached": detached,
            "media_ids": media_ids,
            "pool_ids": list(source),
        }
        out.append(row)
        overlaps += _walk(
            node["children"], media_ids, every_id, tags, out, depth + 1, row
        )
    return overlaps


def _measure(nodes, repeats, tolerance: float) -> None:
    """Give every row its exposure, its deviation and its children sum.

    A family's exposure is what training really sees of it: the repeats of
    its media, summed. The deviation is that exposure as a share of the
    family's pool, minus the target, in points — the unit the legend reads.
    """
    by_id = {node["id"]: node for node in nodes}
    for node in nodes:
        node["exposure"] = sum(
            repeats[media_id] for media_id in node["media_ids"]
        )
        node["parent_exposure"] = sum(
            repeats[media_id] for media_id in node["pool_ids"]
        )
    for node in nodes:
        node["deviation"] = _deviation(node)
        node["within_tolerance"] = (
            node["deviation"] is not None
            and abs(node["deviation"]) <= tolerance
        )
        # Sub-families are allowed to sum past their parent: a media
        # matching two of them is shown fully in each, which is exactly
        # what training does. Reported, never corrected.
        covered = sum(
            by_id[child["id"]]["exposure"]
            for child in node["node"]["children"]
            if child["inherit"] and child["id"] in by_id
        )
        node["children_sum"] = (
            round(covered / node["exposure"] * 100)
            if node["exposure"] and covered > node["exposure"]
            else None
        )
        node.pop("node", None)


def _deviation(node):
    """Return the distance to a family's target, in points of exposure."""
    if node["target"] is None or not node["parent_exposure"]:
        return None
    share = node["exposure"] / node["parent_exposure"] * 100
    return round(share - node["target"], 1)


def most_repeated(dataset_id: int, nodes, repeats, max_repeats: int) -> list:
    """Return the media the solver leans on hardest, worst first.

    A high repeat count is a *symptom*: the dataset is thin on that
    combination, and the cure is more images rather than more copies. The
    panel therefore carries what a library search needs to go find them —
    the union of the words of every family the media landed in.
    """
    counts = sorted(
        (
            (count, media_id)
            for media_id, count in repeats.items()
            if count > 1
        ),
        key=lambda pair: (-pair[0], pair[1]),
    )[:MOST_REPEATED]
    if not counts:
        return []
    ranked = sorted(count for count in repeats.values() if count > 0)
    median = ranked[len(ranked) // 2] if ranked else 1
    hot_at = max(HOT_MEDIAN_FACTOR * median, max_repeats * HOT_CAP_RATIO)
    ids = [media_id for _, media_id in counts]
    names = {
        int(item["key"]): item
        for item in storage.list_media_page(
            dataset_id, 0, len(ids), media_id_filter=ids
        )
    }
    rows = []
    for count, media_id in counts:
        item = names.get(media_id)
        if item is None:
            continue
        families = [
            node for node in nodes if media_id in set(node["media_ids"])
        ]
        rows.append(
            {
                "key": str(media_id),
                "name": item["name"],
                "is_video": item["is_video"],
                "thumb": f"/api/media/{media_id}/thumb",
                "repeats": count,
                "hot": count >= hot_at,
                "families": [
                    {"node_id": node["id"], "label": node["label"]}
                    for node in families[:3]
                ],
                "words": _union_words(families),
            }
        )
    return rows


def _union_words(families) -> list:
    """Return every word of a media's families, de-duplicated, in order."""
    words: list = []
    seen = set()
    for node in families:
        for word in node.get("words", ()):
            if word.lower() not in seen:
                seen.add(word.lower())
                words.append(word)
    return words


def _tags_of(media_ids) -> dict:
    """Return ``{media_id: [tag names]}`` for a whole dataset, in bulk."""
    return {
        media_id: [row["name"] for row in rows]
        for media_id, rows in store.tags_for_media_bulk(media_ids).items()
    }


def node_title(node) -> str:
    """Return a node's breadcrumb title ("woman / portrait")."""
    return PATH_SEPARATOR.join(node["path"])
