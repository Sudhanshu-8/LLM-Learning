"""Tests for SQLite candle and prediction persistence."""

from __future__ import annotations

import tempfile
import unittest
import sqlite3
from pathlib import Path

import pandas as pd

from app.database import DatabaseManager


class DatabaseTests(unittest.TestCase):
    """Exercise the required SQLite schema and operations."""

    def test_candles_are_upserted_and_predictions_are_listed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            database = DatabaseManager(
                Path(temporary_directory) / "stocks.db"
            )
            frame = pd.DataFrame(
                {
                    "open": [100.0],
                    "high": [102.0],
                    "low": [99.0],
                    "close": [101.0],
                    "volume": [1000.0],
                },
                index=pd.to_datetime(["2026-01-01"]),
            )
            self.assertEqual(1, database.upsert_stocks("TEST.NS", frame))
            self.assertEqual(1, database.upsert_stocks("TEST.NS", frame))
            prediction_id = database.add_prediction(
                "TEST.NS",
                "BUY",
                62.5,
                "2026-01-01T00:00:00",
                101.0,
                "Random Forest",
                "2026-01-01T00:00:00+00:00",
                0.005,
            )
            duplicate_id = database.add_prediction(
                "TEST.NS",
                "BUY",
                62.5,
                "2026-01-01T00:00:00",
                101.0,
                "Random Forest",
                "2026-01-01T00:00:00+00:00",
                0.005,
            )
            database.settle_prediction(
                prediction_id,
                "BUY",
                103.0,
                True,
            )
            history = database.prediction_history("TEST.NS")
            summary = database.paper_trading_summary("TEST.NS")

            with database.connection() as connection:
                stock_count = connection.execute(
                    "SELECT COUNT(*) FROM stocks"
                ).fetchone()[0]

        self.assertEqual(1, stock_count)
        self.assertEqual("BUY", history[0].prediction)
        self.assertEqual(62.5, history[0].confidence)
        self.assertEqual(prediction_id, duplicate_id)
        self.assertEqual("SETTLED", history[0].status)
        self.assertTrue(history[0].correct)
        self.assertEqual(100.0, summary.win_rate)
        self.assertEqual(1, summary.settled)

    def test_legacy_prediction_schema_is_migrated(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "legacy.db"
            connection = sqlite3.connect(path)
            connection.execute(
                """
                CREATE TABLE predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    prediction TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    timestamp TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                INSERT INTO predictions (
                    symbol, prediction, confidence, timestamp
                ) VALUES ('TEST.NS', 'DOWN', 55.0, '2026-01-01T00:00:00')
                """
            )
            connection.commit()
            connection.close()

            database = DatabaseManager(path)
            history = database.prediction_history("TEST.NS")

        self.assertEqual(1, len(history))
        self.assertEqual("LEGACY", history[0].status)
        self.assertIsNone(history[0].candle_date)

    def test_self_training_watchlist_and_raw_accuracy(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            database = DatabaseManager(
                Path(temporary_directory) / "stocks.db"
            )
            database.replace_self_training_watchlist(
                ["RELIANCE.NS", "TCS.NS"]
            )
            prediction_id, created = (
                database.add_self_training_prediction(
                    "RELIANCE.NS",
                    "NO TRADE",
                    "NO SIGNAL",
                    False,
                    58.0,
                    "2026-01-01T00:00:00",
                    100.0,
                    "Random Forest",
                    "revision-1",
                    0.005,
                )
            )
            duplicate_id, duplicate_created = (
                database.add_self_training_prediction(
                    "RELIANCE.NS",
                    "NO TRADE",
                    "NO SIGNAL",
                    False,
                    58.0,
                    "2026-01-01T00:00:00",
                    100.0,
                    "Random Forest",
                    "revision-1",
                    0.005,
                )
            )
            database.settle_self_training_prediction(
                prediction_id,
                "NO TRADE",
                100.2,
                True,
            )
            metrics = database.self_training_metrics("RELIANCE.NS")
            history = database.self_training_prediction_history()
            watchlist = database.self_training_watchlist()

        self.assertTrue(created)
        self.assertFalse(duplicate_created)
        self.assertEqual(prediction_id, duplicate_id)
        self.assertEqual(2, len(watchlist))
        self.assertEqual(1, metrics.settled)
        self.assertEqual(100.0, metrics.accuracy)
        self.assertEqual(0, metrics.actionable_settled)
        self.assertEqual("NO SIGNAL", history[0].displayed_signal)


if __name__ == "__main__":
    unittest.main()
