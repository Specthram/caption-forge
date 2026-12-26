"""Versioned thumbnail URLs, so a browser keeps a grid's images for good.

A bare ``/api/media/{id}/thumb`` must be asked again on every visit: the
picture behind it changes when a watermark is patched. The grids append a
version naming the exact pixels (``?v=``), which makes the response safe to
cache for as long as the browser likes — new pixels get a new URL.
"""

from src import sqlite_store as store
from src import wm_compose

_VERSION_LENGTH = 16


def version_of(sha256: str, composed: str | None) -> str:
    """Return the version of a media's thumbnail.

    ``composed`` is the hash of its watermark composite, None without one.
    """
    return (composed or sha256)[:_VERSION_LENGTH]


def stamp(cards: list) -> list:
    """Version the ``thumb`` URL of a page of cards in place; return it.

    Two queries for the whole page, whatever its size. Each card names its
    media by ``key``.
    """
    ids = [int(card["key"]) for card in cards]
    hashes = store.media_sha256_bulk(ids)
    zones = store.zones_bulk(ids)
    for card, media_id in zip(cards, ids):
        sha256 = hashes.get(media_id)
        if sha256 is None:
            continue
        composed = wm_compose.composed_sha(sha256, zones.get(media_id, []))
        version = version_of(sha256, composed)
        card["thumb"] = f"/api/media/{media_id}/thumb?v={version}"
    return cards
