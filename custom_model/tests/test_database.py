"""Tests for local chat persistence."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from database import DatabaseManager


class DatabaseTests(unittest.TestCase):
    """Verify chat CRUD with a temporary SQLite file."""

    def test_session_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            database = DatabaseManager(Path(temporary_directory) / "test.db")
            database.add_message("session", "user", "Hello")
            database.add_message("session", "assistant", "Hi")

            messages = database.get_messages("session")
            sessions = database.list_sessions()
            deleted = database.delete_session("session")

        self.assertEqual(["user", "assistant"], [item.role for item in messages])
        self.assertEqual("Hello", sessions[0].title)
        self.assertEqual(2, deleted)


if __name__ == "__main__":
    unittest.main()
