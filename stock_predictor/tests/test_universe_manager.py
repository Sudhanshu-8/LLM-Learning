"""Tests for resumable background universe preparation."""

from __future__ import annotations

import time
import unittest
from unittest.mock import MagicMock, patch

from app.universe_manager import UniversePreparationManager


class UniversePreparationTests(unittest.TestCase):
    """Verify progress, skips, and training without network access."""

    def test_missing_models_are_trained_in_background(self) -> None:
        service = MagicMock()
        service.trainer.is_artifact_current.side_effect = (
            lambda symbol: symbol == "A.NS"
        )
        with patch(
            "app.universe_manager.SCANNER_UNIVERSES",
            {"nifty50": ("A.NS", "B.NS")},
        ):
            manager = UniversePreparationManager(service)
            manager.start("nifty50")
            deadline = time.monotonic() + 2
            status = manager.status()
            while status.status == "running" and time.monotonic() < deadline:
                time.sleep(0.01)
                status = manager.status()

        self.assertEqual("completed", status.status)
        self.assertEqual(2, status.processed)
        self.assertEqual(1, status.skipped)
        self.assertEqual(1, status.trained)
        service.train.assert_called_once_with("B.NS")


if __name__ == "__main__":
    unittest.main()
