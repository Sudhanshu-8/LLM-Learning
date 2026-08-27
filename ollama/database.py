"""SQLite persistence for local chat conversations."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Final


LOGGER = logging.getLogger(__name__)
VALID_ROLES: Final = {"user", "assistant", "system"}


class DatabaseError(RuntimeError):
    """Raised when a chat persistence operation fails."""


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """One persisted conversation message."""

    id: int
    session_id: str
    role: str
    message: str
    timestamp: str


@dataclass(frozen=True, slots=True)
class ChatSession:
    """Summary information used by the previous-chat list."""

    session_id: str
    title: str
    updated_at: str
    message_count: int


class DatabaseManager:
    """Manage SQLite schema and CRUD operations for chat messages."""

    def __init__(self, database_path: Path | str) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_database()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open, configure, and reliably close a SQLite connection."""
        connection = sqlite3.connect(self.database_path, timeout=10)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA busy_timeout = 5000")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize_database(self) -> None:
        """Create the required schema and indexes if they do not exist."""
        try:
            with self._connect() as connection:
                connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS chats (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT NOT NULL,
                        role TEXT NOT NULL
                            CHECK (role IN ('user', 'assistant', 'system')),
                        message TEXT NOT NULL,
                        timestamp TEXT NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_chats_session
                        ON chats (session_id);
                    CREATE INDEX IF NOT EXISTS idx_chats_session_order
                        ON chats (session_id, id);
                    """
                )
        except sqlite3.Error as exc:
            LOGGER.exception("Could not initialize the chat database")
            raise DatabaseError("Could not initialize local chat storage.") from exc

    def add_message(self, session_id: str, role: str, message: str) -> int:
        """Persist a message and return its database identifier."""
        if not session_id.strip():
            raise ValueError("Session ID cannot be empty.")
        if role not in VALID_ROLES:
            raise ValueError(f"Unsupported chat role: {role}")
        if not message.strip():
            raise ValueError("Message cannot be empty.")

        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            with self._connect() as connection:
                cursor = connection.execute(
                    """
                    INSERT INTO chats (session_id, role, message, timestamp)
                    VALUES (?, ?, ?, ?)
                    """,
                    (session_id, role, message, timestamp),
                )
                return int(cursor.lastrowid)
        except sqlite3.Error as exc:
            LOGGER.exception("Could not save message for session %s", session_id)
            raise DatabaseError("Could not save the message locally.") from exc

    def get_messages(self, session_id: str) -> list[ChatMessage]:
        """Return all messages in a session in insertion order."""
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    """
                    SELECT id, session_id, role, message, timestamp
                    FROM chats
                    WHERE session_id = ?
                    ORDER BY id ASC
                    """,
                    (session_id,),
                ).fetchall()
            return [ChatMessage(**dict(row)) for row in rows]
        except sqlite3.Error as exc:
            LOGGER.exception("Could not load session %s", session_id)
            raise DatabaseError("Could not load the selected chat.") from exc

    def list_sessions(self, limit: int = 100) -> list[ChatSession]:
        """Return recent non-empty sessions with a derived title."""
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    """
                    SELECT
                        c.session_id,
                        COALESCE(
                            (
                                SELECT c2.message
                                FROM chats AS c2
                                WHERE c2.session_id = c.session_id
                                  AND c2.role = 'user'
                                ORDER BY c2.id ASC
                                LIMIT 1
                            ),
                            'Untitled chat'
                        ) AS title,
                        MAX(c.timestamp) AS updated_at,
                        COUNT(*) AS message_count
                    FROM chats AS c
                    GROUP BY c.session_id
                    ORDER BY MAX(c.id) DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            return [ChatSession(**dict(row)) for row in rows]
        except sqlite3.Error as exc:
            LOGGER.exception("Could not list chat sessions")
            raise DatabaseError("Could not load previous chats.") from exc

    def delete_session(self, session_id: str) -> int:
        """Delete a session and return the number of removed messages."""
        try:
            with self._connect() as connection:
                cursor = connection.execute(
                    "DELETE FROM chats WHERE session_id = ?",
                    (session_id,),
                )
                return cursor.rowcount
        except sqlite3.Error as exc:
            LOGGER.exception("Could not delete session %s", session_id)
            raise DatabaseError("Could not delete the selected chat.") from exc

    def close(self) -> None:
        """Compatibility hook; operations use short-lived connections."""
