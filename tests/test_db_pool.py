"""Tests for the reuse of database connections (:mod:`src.db_pool`)."""

import sqlite3
import threading
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from server.main import app
from src import db
from src import db_backup
from src import db_pool
from src import sqlite_store as store


@pytest.fixture(name="db_file")
def _db_file(tmp_path, monkeypatch):
    """Point the app at a fresh database file."""
    path = tmp_path / "cforge.db"
    monkeypatch.setattr(db, "get_db_path", lambda: path)
    monkeypatch.setattr(db_backup, "DB_BACKUP_DIR", tmp_path / "backups")
    db.ensure_database()
    yield path
    db.close_idle_connections()


def _in_thread(work) -> None:
    """Run ``work`` in another thread, to its end."""
    thread = threading.Thread(target=work)
    thread.start()
    thread.join(timeout=20)
    assert not thread.is_alive()


def test_a_closed_connection_is_reused_by_any_thread(db_file):
    """The next caller gets the same one, still configured."""
    first = db.connect()
    first.close()
    seen = []

    def work():
        with closing(db.connect()) as conn:
            seen.append(conn)
            seen.append(conn.execute("PRAGMA foreign_keys").fetchone()[0])

    _in_thread(work)
    assert seen[0] is first
    assert seen[1] == 1


def test_nested_connections_are_distinct(db_file):
    """An inner write never joins the outer caller's transaction."""
    with closing(db.connect()) as outer, closing(db.connect()) as inner:
        assert outer is not inner


def test_uncommitted_work_is_dropped_on_close(db_file):
    """The next caller never inherits an open transaction."""
    with closing(db.connect()) as conn:
        conn.execute("INSERT INTO dataset (name) VALUES ('ghost')")
        assert conn.in_transaction
    with closing(db.connect()) as again:
        assert again is conn
        assert not again.in_transaction
    assert store.list_datasets() == []


def test_closing_twice_hands_it_back_once(db_file):
    """A double close must not put one connection in two hands."""
    conn = db.connect()
    conn.close()
    conn.close()
    with closing(db.connect()) as first, closing(db.connect()) as second:
        assert first is not second


def test_changing_database_drops_the_old_connections(
    db_file, tmp_path, monkeypatch
):
    """A connection to the previous file is closed, idle or returned."""
    idle, lent = db.connect(), db.connect()
    idle.close()
    monkeypatch.setattr(db, "get_db_path", lambda: tmp_path / "other.db")
    with closing(db.connect()) as conn:
        assert conn not in (idle, lent)
    lent.close()
    for stale in (idle, lent):
        with pytest.raises(sqlite3.ProgrammingError):
            stale.execute("SELECT 1")


def test_a_burst_leaves_few_connections_open(db_file):
    """Past the cap, a returned connection is really closed."""
    burst = [db.connect() for _ in range(db_pool.MAX_IDLE + 3)]
    for conn in burst:
        conn.close()
    still_open = 0
    for conn in burst:
        try:
            conn.execute("SELECT 1")
            still_open += 1
        except sqlite3.ProgrammingError:
            pass
    assert still_open == db_pool.MAX_IDLE


def test_parallel_writers_lose_nothing(db_file):
    """Threads sharing the pool each commit their own rows."""
    errors = []

    def work(worker):
        try:
            for index in range(20):
                store.create_dataset(f"{worker}-{index}")
        except Exception as exc:  # pylint: disable=broad-exception-caught
            errors.append(exc)

    threads = [
        threading.Thread(target=work, args=(worker,)) for worker in range(6)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    assert len(store.list_datasets()) == 120


def test_exclusive_access_waits_for_the_users_of_the_database(db_file):
    """It refuses while a connection is lent, and holds newcomers back."""
    with closing(db.connect()):
        with pytest.raises(TimeoutError):
            with db.exclusive_access(timeout=0.05):
                pass
    order = []

    def work():
        with closing(db.connect()):
            order.append("reader")

    with db.exclusive_access():
        thread = threading.Thread(target=work)
        thread.start()
        thread.join(timeout=0.2)
        order.append("exclusive")
    thread.join(timeout=20)
    assert order == ["exclusive", "reader"]


def test_restoring_leaves_no_connection_on_the_old_file(db_file):
    """A restore under reuse shows the snapshot, and stays writable."""
    store.create_dataset("kept")
    snapshot = db_backup.create_backup()
    store.create_dataset("undone")
    db_backup.restore_backup(snapshot.name)
    store.create_dataset("after")
    names = {row["name"] for row in store.list_datasets()}
    assert names == {"kept", "after"}


def test_the_restore_route_reports_a_busy_database(store_db, monkeypatch):
    """The user is told to stop the job instead of getting a crash."""

    def busy(_filename):
        raise TimeoutError

    monkeypatch.setattr(db_backup, "restore_backup", busy)
    with TestClient(app) as client:
        response = client.post(
            "/api/system/restore", json={"filename": "cforge_x.db"}
        )
    assert response.status_code == 409
    assert "in use" in response.json()["detail"]
