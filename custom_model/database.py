"""SQLite persistence for local conversations."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """One saved user or assistant message."""

    id: int
    session_id: str
    role: str
    message: str
    timestamp: str


@dataclass(frozen=True, slots=True)
class ChatSession:
    """Summary shown in the previous-chat list."""

    session_id: str
    title: str
    updated_at: str
    message_count: int


class DatabaseManager:
    """Create and query the local SQLite chat database."""

    def __init__(self, database_path: Path | str) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path, timeout=10)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("PRAGMA busy_timeout = 5000")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS chats (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL
                        CHECK (role IN ('user', 'assistant')),
                    message TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chat_session
                    ON chats (session_id, id);
                """
            )

    def add_message(self, session_id: str, role: str, message: str) -> int:
        """Store one message and return its identifier."""
        if role not in {"user", "assistant"}:
            raise ValueError("Role must be 'user' or 'assistant'.")
        if not message.strip():
            raise ValueError("Message cannot be empty.")

        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO chats (session_id, role, message, timestamp)
                VALUES (?, ?, ?, ?)
                """,
                (session_id, role, message.strip(), timestamp),
            )
            return int(cursor.lastrowid)

    def get_messages(self, session_id: str) -> list[ChatMessage]:
        """Load a complete conversation in order."""
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT id, session_id, role, message, timestamp
                FROM chats
                WHERE session_id = ?
                ORDER BY id
                """,
                (session_id,),
            ).fetchall()
        return [ChatMessage(**dict(row)) for row in rows]

    def list_sessions(self) -> list[ChatSession]:
        """List saved sessions with first-message titles."""
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT
                    c.session_id,
                    (
                        SELECT first.message
                        FROM chats AS first
                        WHERE first.session_id = c.session_id
                          AND first.role = 'user'
                        ORDER BY first.id
                        LIMIT 1
                    ) AS title,
                    MAX(c.timestamp) AS updated_at,
                    COUNT(*) AS message_count
                FROM chats AS c
                GROUP BY c.session_id
                ORDER BY MAX(c.id) DESC
                """
            ).fetchall()
        return [ChatSession(**dict(row)) for row in rows]

    def delete_session(self, session_id: str) -> int:
        """Delete all messages in a session."""
        with self._connection() as connection:
            cursor = connection.execute(
                "DELETE FROM chats WHERE session_id = ?",
                (session_id,),
            )
            return cursor.rowcount
