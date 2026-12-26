"""Dataset-wide literal search and replace over captions.

A thin engine on top of :mod:`src.storage`: it reads a whole dataset's
captions for one caption type, counts literal matches, and rewrites the ones
that hit. Each modified caption is written through
:func:`src.storage.write_caption` as a new revision, so a replace stays
reversible from the media's revision dropdown.

Searching spans the dataset rather than the visible grid page, so this is one
of the deliberate whole-set readers. The virtual :data:`src.storage.TAGS_TYPE`
has no editable caption text and never matches.
"""

import re

from src import storage


def _count_occurrences(text: str, find: str, ignore_case: bool) -> int:
    """Return how many times ``find`` occurs literally in ``text``."""
    if ignore_case:
        return text.lower().count(find.lower())
    return text.count(find)


def _replaced(text: str, find: str, replace: str, ignore_case: bool) -> str:
    """Return ``text`` with every literal ``find`` swapped for ``replace``."""
    if not ignore_case:
        return text.replace(find, replace)
    # A lambda replacement keeps ``replace`` literal: re.sub would otherwise
    # read backslash escapes and group references in it.
    return re.sub(re.escape(find), lambda _: replace, text, flags=re.I)


def _dataset_caption_texts(dataset_ref, caption_type: str) -> dict:
    """Return ``{key: text}`` for every media of a dataset, whole set."""
    if caption_type == storage.TAGS_TYPE:
        return {}
    keys = [item["key"] for item in storage.list_media(dataset_ref)]
    return storage.read_captions_bulk(dataset_ref, keys, caption_type)


def count_matches(
    dataset_ref, caption_type: str, find: str, ignore_case: bool = True
) -> dict:
    """Return what a literal search would hit across a dataset's captions.

    Parameters
    ----------
    dataset_ref : int or str
        The Caption tab's current-dataset reference.
    caption_type : str
        The caption type to search; the virtual tags type never matches.
    find : str
        The literal term to look for; an empty term matches nothing.
    ignore_case : bool
        Whether the search is case-insensitive (the default).

    Returns
    -------
    dict
        ``{"occurrences": int, "captions": int, "media": int}`` — total hits,
        how many captions carry at least one, and how many were scanned.
    """
    texts = _dataset_caption_texts(dataset_ref, caption_type)
    if not find:
        return {"occurrences": 0, "captions": 0, "media": len(texts)}
    occurrences = 0
    captions = 0
    for text in texts.values():
        hits = _count_occurrences(text, find, ignore_case)
        if hits:
            occurrences += hits
            captions += 1
    return {
        "occurrences": occurrences,
        "captions": captions,
        "media": len(texts),
    }


def matching_media_ids(
    dataset_ref, caption_type: str, find: str, ignore_case: bool = True
) -> set:
    """Return the media ids whose caption literally contains ``find``.

    Powers the Caption grid's live Search & replace filter: only the media
    kept here are paged into the gallery. An empty term matches nothing (the
    caller treats that as "no filter"); the virtual tags type never matches.

    Parameters
    ----------
    dataset_ref : int or str
        The Caption tab's current-dataset reference.
    caption_type : str
        The caption type to search; the virtual tags type never matches.
    find : str
        The literal term to look for.
    ignore_case : bool
        Whether the search is case-insensitive (the default).

    Returns
    -------
    set of int
        The ids of the media whose caption matches, empty when none do.
    """
    if not find:
        return set()
    texts = _dataset_caption_texts(dataset_ref, caption_type)
    return {
        int(key)
        for key, text in texts.items()
        if _count_occurrences(text, find, ignore_case)
    }


def replace_all(
    dataset_ref,
    caption_type: str,
    find: str,
    replace: str,
    ignore_case: bool = True,
) -> dict:
    """Replace a literal term across every caption of a dataset.

    Captions without a match are left untouched, so only the ones counted by
    :func:`count_matches` gain a revision.

    Parameters
    ----------
    dataset_ref : int or str
        The Caption tab's current-dataset reference.
    caption_type : str
        The caption type to rewrite; the virtual tags type is a no-op.
    find : str
        The literal term to replace; an empty term changes nothing.
    replace : str
        The literal replacement text.
    ignore_case : bool
        Whether the search is case-insensitive (the default).

    Returns
    -------
    dict
        The same counters as :func:`count_matches`, describing what was
        actually replaced.
    """
    texts = _dataset_caption_texts(dataset_ref, caption_type)
    if not find:
        return {"occurrences": 0, "captions": 0, "media": len(texts)}
    occurrences = 0
    captions = 0
    for key, text in texts.items():
        hits = _count_occurrences(text, find, ignore_case)
        if not hits:
            continue
        storage.write_caption(
            dataset_ref,
            key,
            caption_type,
            _replaced(text, find, replace, ignore_case),
            source="replace",
            message=f'search & replace "{find} → {replace}"',
        )
        occurrences += hits
        captions += 1
    return {
        "occurrences": occurrences,
        "captions": captions,
        "media": len(texts),
    }
