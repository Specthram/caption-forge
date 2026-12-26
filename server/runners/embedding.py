"""Embedding of many media rows, shared by the Index and report jobs."""

import logging
from contextlib import closing

from src import embeddings
from src import sqlite_store as store

logger = logging.getLogger(__name__)


def _store_batch(model_id: str, pairs: list, on_failure) -> int:
    """Save ``(row, vector blob)`` pairs together; return how many were.

    When the transaction fails — a media deleted since the job started — the
    pairs are saved one by one, so only the faulty media is lost.
    """
    if not pairs:
        return 0
    try:
        store.upsert_media_embeddings(
            model_id, [(row["id"], blob) for row, blob in pairs]
        )
        return len(pairs)
    except Exception:  # pylint: disable=broad-except
        logger.warning("batch write failed, saving one by one", exc_info=True)
    saved = 0
    for row, blob in pairs:
        try:
            store.upsert_media_embedding(row["id"], model_id, blob)
            saved += 1
        except Exception as exc:  # pylint: disable=broad-except
            on_failure(row, exc)
    return saved


def embed_rows(rows, model_id: str, embed_images, on_failure):
    """Embed media rows batch by batch, saving each batch as it completes.

    Close the generator when leaving it early (a stop request), before the
    model is unloaded. The batches already yielded are saved.

    Parameters
    ----------
    rows : iterable of dict
        The media to embed, with their ``id`` and ``eff_path``.
    model_id : str
        The key the vectors are stored under.
    embed_images : callable
        The loaded engine's ``embed_images``.
    on_failure : callable
        ``on_failure(row, error)`` is called for each media left without a
        vector; ``error`` is None when its file is missing from the disk.

    Yields
    ------
    tuple of int
        ``(processed, saved)`` media counts of the batch just done.
    """
    present = []
    missing = 0
    for row in rows:
        if row["eff_path"]:
            present.append(row)
        else:
            on_failure(row, None)
            missing += 1
    if missing:
        yield missing, 0
    with closing(embed_images([row["eff_path"] for row in present])) as done:
        for batch in done:
            pairs = []
            for item in batch:
                row = present[item.index]
                if item.error is None:
                    blob = embeddings.vector_to_blob(item.vector)
                    pairs.append((row, blob))
                else:
                    on_failure(row, item.error)
            yield len(batch), _store_batch(model_id, pairs, on_failure)
