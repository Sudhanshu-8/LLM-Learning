"""Tests for technical features and 4-candle signal labels."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from app.config import FEATURE_COLUMNS, SETTINGS
from app.indicators import IndicatorEngine


def synthetic_candles(rows: int = 320) -> pd.DataFrame:
    """Create deterministic OHLCV data for unit tests."""
    index = pd.date_range("2024-01-01", periods=rows, freq="D")
    trend = np.linspace(100, 160, rows)
    wave = np.sin(np.arange(rows) / 4) * 3
    close = trend + wave
    return pd.DataFrame(
        {
            "open": close - 0.4,
            "high": close + 1.5,
            "low": close - 1.5,
            "close": close,
            "volume": 1_000_000 + np.arange(rows) * 100,
        },
        index=index,
    )


def synthetic_context(candles: pd.DataFrame) -> pd.DataFrame:
    """Create aligned NIFTY, VIX, and sector context."""
    rows = len(candles)
    return pd.DataFrame(
        {
            "nifty_close": np.linspace(20_000, 22_000, rows),
            "vix_close": 14 + np.sin(np.arange(rows) / 10),
            "sector_close": np.linspace(10_000, 10_900, rows),
        },
        index=candles.index,
    )


class IndicatorTests(unittest.TestCase):
    """Verify required features and target alignment."""

    def test_all_features_are_calculated(self) -> None:
        candles = synthetic_candles()
        frame = IndicatorEngine().calculate(
            candles,
            synthetic_context(candles),
        )
        self.assertTrue(set(FEATURE_COLUMNS).issubset(frame.columns))

    def test_target_represents_four_candle_direction(self) -> None:
        candles = synthetic_candles()
        training = IndicatorEngine().training_frame(
            candles,
            synthetic_context(candles),
        )
        final_index = training.index[-1]
        source_position = candles.index.get_loc(final_index)
        horizon = SETTINGS.prediction_horizon_candles
        future_return = (
            candles.iloc[source_position + horizon]["close"]
            / candles.iloc[source_position]["close"]
            - 1
        )
        expected = (
            2
            if future_return > SETTINGS.neutral_return_threshold
            else 0
            if future_return < -SETTINGS.neutral_return_threshold
            else 1
        )
        self.assertEqual(expected, int(training.iloc[-1]["target"]))
        self.assertEqual(
            candles.index[-1 - SETTINGS.prediction_horizon_candles],
            training.index[-1],
        )
        self.assertTrue(set(training["target"].unique()).issubset({0, 1, 2}))

    def test_latest_features_include_unlabeled_last_candle(self) -> None:
        candles = synthetic_candles()
        latest = IndicatorEngine().latest_feature_row(
            candles,
            synthetic_context(candles),
        )
        self.assertEqual(candles.index[-1], latest.index[-1])


if __name__ == "__main__":
    unittest.main()
