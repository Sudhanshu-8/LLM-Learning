"""Tests for one-month sequential 15-minute learning."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from app.adaptive_learning import AdaptiveLearningManager
from app.config import FEATURE_COLUMNS


class AdaptiveLearningTests(unittest.TestCase):
    """Verify predict-reveal-update behavior without network access."""

    def test_each_evaluation_candle_updates_online_model(self) -> None:
        rows = 2200
        index = pd.date_range(
            "2026-01-01",
            periods=rows,
            freq="30min",
        )
        wave = np.sin(np.arange(rows) / 8)
        frame = pd.DataFrame(
            {
                column: wave + position * 0.001
                for position, column in enumerate(FEATURE_COLUMNS)
            },
            index=index,
        )
        frame["target"] = np.where(
            wave > 0.3,
            2,
            np.where(wave < -0.3, 0, 1),
        )
        manager = AdaptiveLearningManager(MagicMock(), MagicMock())

        result = manager._learn_frame(frame)

        self.assertGreater(result["initial_training_rows"], 250)
        self.assertGreater(result["total_predictions"], 50)
        self.assertEqual(
            result["total_predictions"],
            len(result["predictions"]),
        )
        self.assertGreaterEqual(result["accuracy"], 0.0)
        self.assertLessEqual(result["accuracy"], 100.0)


if __name__ == "__main__":
    unittest.main()
