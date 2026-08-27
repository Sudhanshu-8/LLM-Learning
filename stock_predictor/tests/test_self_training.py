"""Tests for selected-stock background self-training."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from app.database import DatabaseManager
from app.self_training import SelfTrainingManager


class SelfTrainingManagerTests(unittest.TestCase):
    """Verify watchlist validation and background processing."""

    def test_selected_stocks_run_in_background(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            database = DatabaseManager(
                Path(temporary_directory) / "stocks.db"
            )
            service = MagicMock()
            service.database = database
            service.trainer.is_artifact_current.return_value = True
            service.self_training_cycle.side_effect = lambda symbol, force: {
                "symbol": symbol,
                "status": "COMPLETED",
                "message": f"Observed {symbol}",
            }
            manager = SelfTrainingManager(service, database)
            dashboard = manager.replace_watchlist(
                ["reliance", "TCS.NS", "RELIANCE.NS"]
            )

            status = manager.start()
            deadline = time.monotonic() + 2
            while status.status == "running" and time.monotonic() < deadline:
                time.sleep(0.01)
                status = manager.status()

            dashboard = manager.dashboard()

        self.assertEqual("completed", status.status)
        self.assertEqual(2, status.succeeded)
        self.assertEqual(
            ["RELIANCE.NS", "TCS.NS"],
            [stock.symbol for stock in dashboard.stocks],
        )
        self.assertEqual(2, service.self_training_cycle.call_count)


if __name__ == "__main__":
    unittest.main()
