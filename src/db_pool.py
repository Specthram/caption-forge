"""Reuse of the SQLite connections opened by :func:`src.db.connect`.

Opening a connection costs far more than the average query it serves: the
file is opened, its schema parsed, and closing the last one checkpoints the
write-ahead log. Callers keep the plain "connect, use, close" pattern;
closing merely hands the connection back here for the next caller.

A connection is lent to one caller at a time, whatever its thread, so two
nested connections never share a transaction — exactly as when each was
opened afresh.
"""

import sqlite3
import threading
import weakref
from contextlib import contextmanager

# Connections kept open between two uses. A burst may lend more; the surplus
# is closed on return.
MAX_IDLE = 8


class PooledConnection(sqlite3.Connection):
    """A connection whose ``close`` hands it back to its pool."""

    pool = None
    target = None

    def close(self) -> None:
        """Hand the connection back, or close it when it has no pool."""
        if self.pool is None:
            super().close()
        else:
            self.pool.release(self)

    def discard(self) -> None:
        """Close the connection for good."""
        super().close()


class ConnectionPool:
    """Idle connections to the current database file.

    Parameters
    ----------
    opener : callable
        ``opener(target)`` returns a new configured
        :class:`PooledConnection`, usable from any thread.
    """

    def __init__(self, opener) -> None:
        """Start empty; connections are opened on demand."""
        self._opener = opener
        self._changed = threading.Condition()
        self._target = None
        self._idle: list = []
        # Weak: a connection its caller forgot to close must not count as
        # lent forever.
        self._lent = weakref.WeakSet()
        self._is_paused = False

    def acquire(self, target) -> PooledConnection:
        """Lend a connection to ``target``, opening one when none is idle."""
        with self._changed:
            self._changed.wait_for(lambda: not self._is_paused)
            if target != self._target:
                self._close_idle()
                self._target = target
            conn = self._idle.pop() if self._idle else self._opener(target)
            conn.pool = self
            conn.target = target
            self._lent.add(conn)
            return conn

    def release(self, conn: PooledConnection) -> None:
        """Take a connection back; closing one twice is harmless.

        Uncommitted work is rolled back, as a real close would do.
        """
        with self._changed:
            if conn not in self._lent:
                return
            self._lent.discard(conn)
            keep = (
                not self._is_paused
                and conn.target == self._target
                and len(self._idle) < MAX_IDLE
            )
            try:
                if conn.in_transaction:
                    conn.rollback()
            except sqlite3.Error:
                keep = False
            if keep:
                self._idle.append(conn)
            else:
                conn.discard()
            self._changed.notify_all()

    def close_idle(self) -> None:
        """Close every connection not in use."""
        with self._changed:
            self._close_idle()

    def _close_idle(self) -> None:
        """Close the idle connections; the lock is held by the caller."""
        while self._idle:
            self._idle.pop().discard()

    @contextmanager
    def paused(self, timeout: float):
        """Run a block while no connection is open.

        New requests wait for the end of the block. Raises ``TimeoutError``
        when a connection is still in use after ``timeout`` seconds.
        """
        with self._changed:
            self._changed.wait_for(lambda: not self._is_paused)
            self._is_paused = True
            self._close_idle()
            is_free = self._changed.wait_for(lambda: not self._lent, timeout)
            if not is_free:
                self._resume()
                raise TimeoutError("the database is in use")
        try:
            yield
        finally:
            with self._changed:
                self._resume()

    def _resume(self) -> None:
        """Let waiting callers through; the lock is held by the caller."""
        self._is_paused = False
        self._changed.notify_all()
