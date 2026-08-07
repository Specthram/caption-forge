"""Word-group balance of a dataset's captions (Caption → Balance tab).

The user defines *word groups* — ``portrait`` / ``full-body`` /
``medium-shot``, or any other axis worth dosing — and the tab shows how the
dataset's media spread across them. The rules are deliberately literal, so a
count is always explainable:

* a word matches a media when, case-insensitively and trimmed, it is a
  **substring of the caption text** or **exactly equal to one of its tags**;
* a media matches a *group* when any of the group's words match, which is why
  one group holds several spellings (``medium-shot`` is not ``medium shot``);
* a media matching exactly one group lands in that group's bucket, a media
  matching several lands in a **mixed** bucket of that exact combination (an
  anomaly worth fixing), a media matching none lands in the "no match" bucket.

The group set itself is dataset-level configuration stored by
:mod:`src.sqlite_store.balance`; nothing here writes. Colours are not decided
here either: the front-end assigns them by bucket order from its own tokens.
"""

from src import sqlite_store as store
from src import storage

#: Bucket key of the media no group matched.
NO_MATCH_KEY = "none"

#: Label the "no match" bucket carries in the legend and on a tile.
NO_MATCH_LABEL = "no match"

#: What joins the labels of a mixed bucket ("portrait + full-body").
LABEL_SEPARATOR = " + "

#: What joins the group ids of a mixed bucket key.
KEY_SEPARATOR = "+"


def normalize_groups(groups) -> list:
    """Return a stored blob as clean ``{id, label, words}`` dicts.

    Groups without an id are dropped (a bucket key must be stable); words
    are trimmed and de-duplicated case-insensitively, keeping the order the
    user typed them in. An empty group is kept: it is a group being written,
    and it simply matches nothing.

    Parameters
    ----------
    groups : iterable of dict
        The blob as stored (see :mod:`src.sqlite_store.balance`).

    Returns
    -------
    list of dict
        ``[{"id": str, "label": str, "words": [str]}]``.
    """
    cleaned = []
    seen_ids = set()
    for group in groups or []:
        if not isinstance(group, dict):
            continue
        group_id = str(group.get("id") or "").strip()
        if not group_id or group_id in seen_ids:
            continue
        seen_ids.add(group_id)
        cleaned.append(
            {
                "id": group_id,
                "label": str(group.get("label") or "").strip(),
                "words": _clean_words(group.get("words")),
            }
        )
    return cleaned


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


def matched_group_ids(text: str, tag_names, groups) -> list:
    """Return the ids of the groups a single media matches.

    Parameters
    ----------
    text : str
        The media's caption text for the type being balanced.
    tag_names : iterable of str
        The media's gallery tags.
    groups : list of dict
        Normalized groups (see :func:`normalize_groups`).

    Returns
    -------
    list of str
        The matching group ids, in the groups' own order.
    """
    haystack = (text or "").lower()
    tags = {str(name).strip().lower() for name in tag_names or []}
    return [
        group["id"]
        for group in groups
        if any(
            word.lower() in haystack or word.lower() in tags
            for word in group["words"]
        )
    ]


def distribution(
    dataset_id: int,
    caption_type: str,
    groups=None,
    include_hidden: bool = False,
) -> dict:
    """Return how a dataset's media spread across its word groups.

    Reads the whole dataset in three queries and no disk access: the ids
    and hidden flags, the effective caption texts, the tags. Cheap enough
    to be a plain synchronous route recomputed after every caption edit,
    which is what makes the tab live.

    Parameters
    ----------
    dataset_id : int
        The dataset to measure.
    caption_type : str
        The caption type the texts are read for; the virtual
        :data:`src.storage.TAGS_TYPE` resolves to the media's tag list.
    groups : list of dict, optional
        The word groups; read from the dataset when omitted.
    include_hidden : bool
        Whether media the user hid in the dataset are counted (default
        no — the distribution then mirrors what a deploy would write).

    Returns
    -------
    dict
        ``{"total", "hidden", "mixed_media", "no_match_media",
        "group_counts", "groups", "buckets"}``. Each bucket is
        ``{"key", "kind", "label", "group_ids", "count", "media_ids"}``
        with ``kind`` in ``group`` | ``mixed`` | ``none``.
    """
    groups = normalize_groups(
        store.get_balance_groups(dataset_id) if groups is None else groups
    )
    flags = store.dataset_media_hidden_flags(dataset_id)
    hidden = sum(1 for is_hidden in flags.values() if is_hidden)
    media_ids = sorted(
        media_id
        for media_id, is_hidden in flags.items()
        if include_hidden or not is_hidden
    )
    texts, tags = _texts_and_tags(dataset_id, media_ids, caption_type)
    matched = {
        media_id: matched_group_ids(
            texts.get(media_id, ""), tags.get(media_id, ()), groups
        )
        for media_id in media_ids
    }
    buckets = _buckets(media_ids, matched, groups)
    group_counts = {group["id"]: 0 for group in groups}
    for ids in matched.values():
        for group_id in ids:
            group_counts[group_id] += 1
    return {
        "total": len(media_ids),
        "hidden": hidden,
        "mixed_media": sum(
            bucket["count"] for bucket in buckets if bucket["kind"] == "mixed"
        ),
        "no_match_media": sum(
            bucket["count"] for bucket in buckets if bucket["kind"] == "none"
        ),
        "group_counts": group_counts,
        "groups": groups,
        "buckets": buckets,
    }


def _texts_and_tags(dataset_id: int, media_ids, caption_type: str):
    """Return ``({media_id: text}, {media_id: [tag names]})`` in bulk."""
    tag_rows = store.tags_for_media_bulk(media_ids)
    tags = {
        media_id: [row["name"] for row in rows]
        for media_id, rows in tag_rows.items()
    }
    if caption_type == storage.TAGS_TYPE:
        # The virtual tags type has no revision: its text *is* the tag list.
        texts = {
            media_id: ", ".join(names) for media_id, names in tags.items()
        }
    else:
        type_id = store.get_or_create_caption_type(caption_type)
        texts = store.dataset_captions_bulk(dataset_id, media_ids, type_id)
    return texts, tags


def _buckets(media_ids, matched, groups) -> list:
    """Return the buckets, single groups first, mixed next, no match last."""
    order = {group["id"]: index for index, group in enumerate(groups)}
    labels = {group["id"]: group["label"] for group in groups}
    members: dict = {}
    for media_id in media_ids:
        members.setdefault(bucket_key(matched[media_id]), []).append(media_id)
    singles, mixed, none = [], [], []
    for key, ids in members.items():
        group_ids = [] if key == NO_MATCH_KEY else key.split(KEY_SEPARATOR)
        bucket = {
            "key": key,
            "kind": _kind(group_ids),
            "label": _label(group_ids, labels),
            "group_ids": group_ids,
            "count": len(ids),
            "media_ids": ids,
        }
        if bucket["kind"] == "group":
            singles.append(bucket)
        elif bucket["kind"] == "mixed":
            mixed.append(bucket)
        else:
            none.append(bucket)
    singles.sort(key=lambda bucket: order.get(bucket["group_ids"][0], 0))
    mixed.sort(key=lambda bucket: (-bucket["count"], bucket["label"]))
    return singles + mixed + none


def bucket_key(group_ids) -> str:
    """Return the bucket key a media's matched group ids fall into."""
    return KEY_SEPARATOR.join(group_ids) if group_ids else NO_MATCH_KEY


def _kind(group_ids) -> str:
    """Return a bucket's kind from the group ids behind it."""
    if not group_ids:
        return "none"
    return "group" if len(group_ids) == 1 else "mixed"


def _label(group_ids, labels) -> str:
    """Return a bucket's legend label ("no match", one, or a combination)."""
    if not group_ids:
        return NO_MATCH_LABEL
    return LABEL_SEPARATOR.join(
        labels.get(group_id) or "untitled" for group_id in group_ids
    )
