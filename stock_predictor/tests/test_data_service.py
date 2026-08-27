"""Tests for yfinance frame normalization."""

from __future__ import annotations

import unittest
from datetime import datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd

from app.data_service import MarketDataService


class DataServiceTests(unittest.TestCase):
    """Verify stable handling of yfinance column layouts."""

    def test_columns_are_normalized(self) -> None:
        frame = pd.DataFrame(
            {
                "Open": [100.0],
                "High": [102.0],
                "Low": [99.0],
                "Close": [101.0],
                "Volume": [1000],
            },
            index=pd.to_datetime(["2026-01-01"]),
        )
        normalized = MarketDataService._normalize_frame(frame)
        self.assertEqual(
            ["open", "high", "low", "close", "volume"],
            normalized.columns.tolist(),
        )

    def test_multi_index_columns_are_supported(self) -> None:
        columns = pd.MultiIndex.from_tuples(
            [
                ("Open", "TEST.NS"),
                ("High", "TEST.NS"),
                ("Low", "TEST.NS"),
                ("Close", "TEST.NS"),
                ("Volume", "TEST.NS"),
            ]
        )
        frame = pd.DataFrame(
            [[100, 102, 99, 101, 1000]],
            columns=columns,
            index=pd.to_datetime(["2026-01-01"]),
        )
        normalized = MarketDataService._normalize_frame(frame)
        self.assertEqual((1, 5), normalized.shape)

    def test_intraday_timestamp_keeps_india_market_time(self) -> None:
        frame = pd.DataFrame(
            {
                "Open": [100.0],
                "High": [102.0],
                "Low": [99.0],
                "Close": [101.0],
                "Volume": [1000],
            },
            index=pd.DatetimeIndex(
                ["2026-06-15 09:15:00"],
                tz="Asia/Kolkata",
            ),
        )

        normalized = MarketDataService._normalize_frame(frame)

        self.assertIsNone(normalized.index.tz)
        self.assertEqual(9, normalized.index[0].hour)
        self.assertEqual(15, normalized.index[0].minute)

    @patch("app.data_service.datetime")
    def test_incomplete_15_minute_candle_is_removed(
        self,
        datetime_mock: MagicMock,
    ) -> None:
        datetime_mock.now.return_value = datetime(
            2026,
            6,
            15,
            10,
            20,
            tzinfo=ZoneInfo("Asia/Kolkata"),
        )
        frame = pd.DataFrame(
            {"close": [100.0, 101.0]},
            index=pd.to_datetime(
                ["2026-06-15 10:00:00", "2026-06-15 10:15:00"]
            ),
        )

        completed = MarketDataService._drop_incomplete_candle(frame, "15m")

        self.assertEqual(1, len(completed))
        self.assertEqual(
            pd.Timestamp("2026-06-15 10:00:00"),
            completed.index[0],
        )

    @patch("app.data_service.yf.Ticker")
    def test_latest_quote_is_normalized_and_cached(
        self,
        ticker_factory: MagicMock,
    ) -> None:
        ticker = ticker_factory.return_value
        ticker.history.return_value = pd.DataFrame(
            {"Close": [101.0]},
            index=pd.to_datetime(["2026-06-12 15:29:00+05:30"]),
        )
        ticker.fast_info = {
            "last_price": 102.5,
            "previous_close": 100.0,
            "currency": "INR",
            "exchange": "NSI",
        }
        service = MarketDataService(MagicMock())

        first = service.latest_quote("TEST.NS")
        second = service.latest_quote("TEST.NS")

        self.assertEqual(102.5, first.price)
        self.assertEqual(2.5, first.change)
        self.assertEqual(2.5, first.change_percent)
        self.assertTrue(first.is_delayed)
        self.assertEqual(first, second)
        ticker_factory.assert_called_once_with("TEST.NS")


if __name__ == "__main__":
    unittest.main()
