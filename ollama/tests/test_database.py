"""Tests for SQLite conversation persistence."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from database import DatabaseManager


class DatabaseManagerTests(unittest.TestCase):
    """Exercise session CRUD behavior against an isolated database."""

    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        database_path = Path(self.temporary_directory.name) / "test.db"
        self.database = DatabaseManager(database_path)

    def tearDown(self) -> None:
        self.database.close()
        self.temporary_directory.cleanup()

    def test_messages_are_stored_in_order(self) -> None:
        self.database.add_message("session-1", "user", "Hello")
        self.database.add_message("session-1", "assistant", "Hi there")

        messages = self.database.get_messages("session-1")

        self.assertEqual(["user", "assistant"], [item.role for item in messages])
        self.assertEqual(["Hello", "Hi there"], [item.message for item in messages])

    def test_sessions_are_listed_by_most_recent_activity(self) -> None:
        self.database.add_message("older", "user", "First chat")
        self.database.add_message("newer", "user", "Second chat")

        sessions = self.database.list_sessions()

        self.assertEqual(["newer", "older"], [item.session_id for item in sessions])
        self.assertEqual("Second chat", sessions[0].title)

    def test_delete_session_only_removes_selected_chat(self) -> None:
        self.database.add_message("keep", "user", "Keep this")
        self.database.add_message("remove", "user", "Remove this")

        deleted_count = self.database.delete_session("remove")

        self.assertEqual(1, deleted_count)
        self.assertEqual([], self.database.get_messages("remove"))
        self.assertEqual(1, len(self.database.get_messages("keep")))

    def test_invalid_role_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.database.add_message("session-1", "invalid", "Hello")


if __name__ == "__main__":
    unittest.main()
