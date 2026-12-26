"""Bulk write of the ``media_embedding`` vectors."""

from contextlib import closing

from src import db


def upsert_media_embeddings(model_id: str, vectors) -> None:
    """Store (or replace) many media's vectors in a single transaction.

    The bulk counterpart of
    :func:`src.sqlite_store.media.upsert_media_embedding`. ``vectors`` holds
    ``(media_id, float32 BLOB)`` pairs. All or nothing: a media deleted
    meanwhile fails the whole call with ``sqlite3.IntegrityError``.
    """
    with closing(db.connect()) as conn:
        with conn:
            conn.executemany(
                "INSERT INTO media_embedding (media_id, model_id, vector) "
                "VALUES (?, ?, ?) "
                "ON CONFLICT (media_id, model_id) DO UPDATE SET "
                "vector = excluded.vector, computed_at = datetime('now')",
                [(media_id, model_id, vector) for media_id, vector in vectors],
            )
