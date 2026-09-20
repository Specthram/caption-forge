r"""Give every uncaptioned video alias its source video's latest caption.

One-shot backfill for clips cut before a placed clip inherited its video's
caption automatically. For each video alias and each caption type the alias
does not carry yet, the text its source video shows in the alias's dataset
is copied as a single new revision — the alias's own history, never the
video's revision tree. Clips that already have a caption are left alone, so
the script is safe to run twice.

A database backup is taken first (see :mod:`src.db_backup`).

``--report`` writes nothing: it lists every video alias with, per caption
type, the length of its own text and of the text its video offers, so a
clip the backfill skipped can be explained (no caption text is printed).

Usage:
======
    venv\Scripts\python.exe tools\inherit_clip_captions.py [--report]

Stop the app before running it.
"""

import sys
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# pylint: disable=wrong-import-position
from src import db  # noqa: E402
from src import db_backup  # noqa: E402
from src import sqlite_store as store  # noqa: E402
from server.env import apply_redirects  # noqa: E402

_ALIASES = (
    "SELECT m.id, m.parent_media_id AS parent, "
    "GROUP_CONCAT(dm.dataset_id) AS datasets, "
    "MIN(dm.dataset_id) AS dataset "
    "FROM media m LEFT JOIN dataset_media dm ON dm.media_id = m.id "
    "WHERE m.clip_range IS NOT NULL AND m.parent_media_id IS NOT NULL "
    "AND m.deleted_at IS NULL GROUP BY m.id ORDER BY m.id"
)

# Per caption type of one media: head length, the length a dataset shows
# (pinned revision or head) and the revision count.
_CAPTIONS = (
    "SELECT t.name AS type, "
    "LENGTH(TRIM(COALESCE(h.content, ''))) AS head, "
    "LENGTH(TRIM(COALESCE(e.content, ''))) AS shown, "
    "(SELECT COUNT(*) FROM caption_revision r "
    "WHERE r.caption_id = c.id) AS revisions "
    "FROM caption c JOIN caption_type t ON t.id = c.caption_type_id "
    "LEFT JOIN caption_revision h ON h.id = c.head_revision_id "
    "LEFT JOIN dataset_caption dc "
    "ON dc.caption_id = c.id AND dc.dataset_id = ? "
    "LEFT JOIN caption_revision e ON e.id = COALESCE("
    "CASE WHEN dc.mode = 'pinned' THEN dc.revision_id END, "
    "c.head_revision_id) "
    "WHERE c.media_id = ? ORDER BY t.name"
)


def _describe(conn, media_id, dataset_id) -> str:
    """Return one media's captions as ``type head/shown (nrev)`` items."""
    rows = conn.execute(_CAPTIONS, (dataset_id, media_id)).fetchall()
    if not rows:
        return "no caption row"
    return ", ".join(
        f"{r['type']} {r['head']}/{r['shown']} ({r['revisions']} rev)"
        for r in rows
    )


def report() -> None:
    """Print every video alias next to what its video could give it."""
    with closing(db.connect_readonly()) as conn:
        aliases = conn.execute(_ALIASES).fetchall()
        print(f"video aliases: {len(aliases)}  (lengths: head/shown)")
        for alias in aliases:
            print(
                f"alias #{alias['id']} datasets [{alias['datasets'] or '-'}]"
                f"\n  alias : {_describe(conn, alias['id'], alias['dataset'])}"
                f"\n  video #{alias['parent']}: "
                f"{_describe(conn, alias['parent'], alias['dataset'])}"
            )


def main(argv=None) -> int:
    """Back the database up, then run the backfill; return an exit code."""
    args = sys.argv[1:] if argv is None else argv
    apply_redirects()
    db.ensure_database()
    if "--report" in args:
        report()
        return 0
    backup = db_backup.create_backup()
    print(f"backup: {backup}")
    copied = store.inherit_missing_clip_captions()
    print(f"captions copied onto video aliases: {copied}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
